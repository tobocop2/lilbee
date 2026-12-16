# Multi-GPU ingest

What `lilbee sync` does on a machine with more than one GPU, measured end to end
with nothing configured.

These runs measured the first design, in which each worker kept a store and the parent
merged the stores. Workers now write the one index and there is no merge: see
[One worker process per GPU](../internals/ingest.md#one-worker-process-per-gpu-ingest_processes).
The throughput figures are the baseline that design is held to.
To repeat a run, see [Stage a corpus and run a benchmark](staging-and-hosts.md).

## Test setup

- **Date:** 2026-07-31
- **Hardware:** RunPod, 2x NVIDIA GeForce RTX 4090 (24 GB each), 96 cores
- **Software:** lilbee at `feat/native-multi-gpu-ingest`, cu124 engine wheel, Python 3.12
- **Embedder:** `Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf`, 1024 dims
- **Corpus:** 20,000 MS MARCO passages, one file each, bucketed 1,000 per directory

## Method

Every run is `lilbee sync` from a directory holding a `.lilbee/` knowledge base.
No environment variables are set: not the device mask, not the data root, not the
engine slot, not the CPU quota. GPU utilisation is sampled every two seconds with
`nvidia-smi`; the row counts are read from the LanceDB tables afterwards.

## Results

### A first sync over the whole corpus

| | |
|---|---|
| Wall clock | 121 s |
| Throughput | 165 docs/sec |
| GPU utilisation, whole run | 68% / 67% |
| GPU utilisation, while embedding | 89% / 87% |
| Fraction of samples with the cards busy | 0.76 |

The two cards are within two points of each other at every stage. That symmetry is
the measurement: the failure this feature removes shows up as one card at 95% and
the rest at 0%, with the run completing and the index correct.

### One index at the end

| | Shards | Merged index | Input |
|---|---|---|---|
| chunks | 20,000 | 20,000 | 20,000 |
| sources | 20,000 | 20,000 | 20,000 |

Two shards, their union equal to the input, and the merged index holding exactly
that. A search against it returns hits from buckets belonging to different shards.

### A second sync with nothing changed

Finished in 8 seconds with the GPUs never waking (busy fraction 0.00), and left the
index at 20,000 chunks rather than 40,000. Both properties matter: a fan-out that
re-embedded, or one whose merge appended a second copy of everything, would pass a
row-count check on the first run and fail on the second.

### A kill mid-run

`kill -9` on the sync, 60 seconds in, with both workers embedding (86% / 79%):

| | |
|---|---|
| Worker processes before the kill | 2 |
| Engine processes before the kill | 2 |
| Orphaned workers after | 0 |
| Orphaned engine processes after | 0 |
| Rows kept in the shards | 8,000 of 20,000 |
| Rows in the merged index | 0 |

Nothing was left holding VRAM, the work already done stayed in the shards, and the
merge correctly did not run against a corpus the workers never finished.

### The sync that resumes after the kill

| | |
|---|---|
| Wall clock | 76 s |
| Throughput | 263 docs/sec |
| GPU utilisation, while embedding | 82% / 89% |
| Rows in the merged index afterwards | 20,000 of 20,000 |

The re-run planned only what the shards were missing, which is why it beat the
first sync's rate, and the index came out at exactly the corpus size. Nothing was
re-embedded and nothing was left behind.

## Is the merged index the index a single process would build?

Matching row counts are weak evidence: they match just as well if the merge
duplicated one source and dropped another. The oracle is a single-process ingest
of the same corpus, diffed against the merged one.

Three ingests of one shared documents dir on 2x RTX 4090, 20,000 passages: a
reference (`ingest_processes = 1`), a floor (the same again), and the candidate
(native fan-out). Embeddings are not deterministic, so the floor is what makes
the drift claim falsifiable: without it, any drift number can be called small.

| Check | Result |
|---|---|
| Same tables, same row count in each | chunks / sources / page texts 20,000, one meta row |
| Same source keys, same file hashes | 0 differ |
| Same embedder identity | matches |
| Same chunk text for every (source, chunk_index) | 0 of 20,000 differ |
| Vector drift against the reference | mean 2.455e-06 |
| Drift a single host shows against its own re-run | mean 2.098e-06 |

The candidate sits at the floor, so what is left is embedding noise rather than
anything the merge did.

Structural checks on the merged store, which the diff above does not cover: no
duplicate source keys, no duplicate `(source, chunk_index)`, no null vectors,
every vector the configured width, exactly one meta row recording the right
dimension, FTS and scalar indexes present on the merged chunks table, and a
search returning five hits drawn from four different buckets.

## Is it as fast as configuring it by hand?

The question that matters for anyone already running one lilbee per card: does
deriving the arrangement cost anything against typing it? Measured on 8x H100
80GB HBM3, 224 cores, 250,000 MS MARCO passages, Qwen3-Embedding-8B Q8 at 4096
dims. Three arms back to back on one box, same corpus, same wheel, no ANN build
in any of them.

| Arm | Mechanism | Ingest | docs/sec | Per-card while embedding | Busy |
|---|---|---|---|---|---|
| A1 | environment variables, 8 workers | 646 s | 387.0 | 91/93/91/90/90/90/90/90 | 0.90 |
| B | native, one bare `lilbee sync` | 647 s | 386.4 | 91/92/89/93/91/90/93/90 | 0.85 |
| A2 | environment variables again | 639 s | 391.2 | 90/93/92/91/90/90/91/90 | 0.91 |

A1 and A2 are the same mechanism run twice, and they disagree by 1.09%. Native
differs from their mean by 0.69%. The gap between mechanisms is smaller than the
gap between two identical runs, so dropping the four environment variables costs
nothing measurable.

Both arms run the same code. An environment-variable worker sees one card, so
the fan-out gate declines and it takes the in-process path; the A/B isolates the
mechanism rather than comparing two builds.

Native additionally pays a 28 s merge at this corpus size, taking it from 386.4
to 370.4 docs/sec end to end. The harness arm does not pay that inside the run
because the operator pays it afterwards by hand.

## What the full 8.8M ingest needs

One run ingested the whole MS MARCO passage corpus. Use it to size a host.

- **Date:** 2026-07-31 20:56 UTC to 2026-08-01 04:13 UTC
- **Hardware:** RunPod EUR-IS-3, 8x NVIDIA H100 SXM 80 GB, 160 vCPU, 1.5 TB RAM, index on a network volume
- **Software:** lilbee 0.6.90b420.dev728 at `feat/native-multi-gpu-ingest`, one bare `lilbee sync`
- **Embedder:** Qwen3-Embedding-8B Q8_0, 4096 dims
- **Corpus:** 8,841,823 passages, one file each, 1,000 files per directory

This run used the first design, in which the parent merged the worker shards by
copying every row. Each figure marked "before the merge change" comes from that
design. The current design has no merge, and no run has measured it at this size.

| | Figure | Source |
|---|---|---|
| Setup, before the sync window (stage, count, pull the 8 GB embedder) | 9 min 25 s, 20:46:41 to 20:56:06 UTC | `ingest.log` |
| Sync wall clock, setup excluded | 26,244 s (7 h 17 m) | `counts` in the run telemetry |
| Host busy, setup included | 7 h 27 m, 20:45:58 to 04:13:34 UTC | `ingest.log` |
| Embed, 8 workers: card, then `rows.csv` | 6 h 05 min, 406 docs/s; all shards full at 6 h 10 m 31 s. The card's 6 h 05 min is the 6.05 h GPU window written as minutes: 6.05 h is 6 h 03 min, and 8,841,823 / 406 docs/s is also 6 h 03 min | dataset card; `rows.csv` |
| Merge, before the merge change: card, then `rows.csv` | 59 min; 6 h 12 m 32 s to 7 h 00 m 32 s, 48 min | dataset card; `rows.csv` |
| Vector and full-text index build: card, then `rows.csv` | 9 min; 17 min from the end of the merge to the end of the sync | dataset card; `rows.csv` |
| Whole sync | 337 docs/s | `SUMMARY.txt` |
| Index on disk (`data/`) | 146 GiB (the dataset card lists 156 GB, the same size in decimal units) | `du` on the volume |
| Shard stores left on the volume, before the merge change | about 147 GiB per the `du` note. The dataset card has 147 GB on the merge row, about 137 GiB. See [Disk](#disk) | `du` on the volume; dataset card |
| Lowest `MemAvailable` | 1,125 GiB, at 5 h 31 min, while embedding | `host.csv` |
| `MemAvailable` at the first sample | 1,443 GiB | `host.csv` |
| `MemAvailable` from the start of the merge to the end | never below 1,423 GiB | `host.csv` |

The 26,244 s window starts after the setup. The card phases and the `rows.csv`
times differ, so the page gives both. The card phases add up to 7 h 13 m. Every
phase time and size above comes from the run records. This page adds no estimate
for the current design.

### Host memory

`host.csv` samples `MemAvailable` every 10 seconds. The values are in MiB, because
`SUMMARY.txt` divides by 1,024 to print its 1,125 figure. This page writes GiB. The pod had
1.5 TB of RAM. The exact `MemTotal` is not recorded.

- `MemAvailable` fell by about 318 GiB, from 1,443 GiB to 1,125 GiB. The fall
  happened during the embed phase, and the low point is 5 h 31 min into the sync.
  This is the host figure for 8 workers, 8 embedding servers and the parent.
- The merge and the index build stayed above 1,423 GiB. The memory peak is not in
  the merge, so the merge change does not alter it.
- The peak memory of each worker process is not recorded.

### Disk

The index is 146 GiB. The run kept the 8 shard stores beside it. The `du` note
says 147 GiB. The dataset card gives no shard size. It gives 147 GB on the merge
row: "fold 8 shards into one index (147 GB) | 59 min". That figure can be the shard
input or the merged table, and 147 GB is 137 GiB. The telemetry does not decide:
`sys.csv` samples the whole network volume, 190 TB used and shared, not the run's
folders. Both copies existed at the end, so the disk need before the merge change
was between about 283 GiB (146 + 137) and 293 GiB (146 + 147). The current design
writes one index and keeps no second copy. It has not been measured at this size.
The disk use during the merge is not recorded.

### Where the run records are

The run records are public in the Hugging Face dataset
[`lilbeee/msmarco-ingest`](https://huggingface.co/datasets/lilbeee/msmarco-ingest),
folder `telemetry/`. They are not in this repository. The files that this page
cites are `ingest.log`, `counts`, `rows.csv`, `host.csv`, `SUMMARY.txt` and
`run.env`. The folder also holds `gpu.csv`, `sys.csv`, `config.toml`,
`extract.summary` and `extract.trace.log.gz`.

### Check against the run records

Recomputed from `rows.csv`, `host.csv`, `counts` and `ingest.log`.

| Figure on this page | Recomputed from the run record | Result |
|---|---|---|
| Sync wall clock 26,244 s | `counts`: `ingest_secs=26244` | match |
| 8,841,823 passages landed | `counts`: `landed` and `shard_sources` | match |
| 337 docs/s for the whole sync | `counts`: `docs_per_s=336.9` | match |
| Setup 9 min 25 s | `ingest.log`: 20:46:41 to 20:56:06 | match |
| Host busy 7 h 27 m | `ingest.log`: 20:45:58 to 04:13:34 | match (7 h 27 m 36 s) |
| All shards full at 6 h 10 m 31 s | `rows.csv`: every shard column at its final count | match |
| Merge 6 h 12 m 32 s to 7 h 00 m 32 s, 48 min | `rows.csv`: merged rows first above 0, then equal to the total | match |
| 17 min from the end of the merge to the end of the sync | `rows.csv`: 16 m 51 s | match |
| `MemAvailable` first sample 1,443 GiB | `host.csv`: 1,477,402 MiB, 1,442.8 GiB | match |
| Lowest `MemAvailable` 1,125 GiB at 5 h 31 min | `host.csv`: 1,151,972 MiB, 1,125.0 GiB, at 5 h 30 m 53 s | match |
| Fall of about 318 GiB | `host.csv`: 317.8 GiB | match |
| Never below 1,423 GiB from the start of the merge | `host.csv`: lowest 1,457,500 MiB, 1,423.3 GiB | match |
| Embed 6 h 05 min | 6.05 h is 6 h 03 min | fixed above |
| Shard stores 147 GiB | card has 147 GB on the merge row, 137 GiB | conflict, stated in [Disk](#disk) |
| Index 146 GiB, card 156 GB | 156 GB is 145.3 GiB | match within rounding |
| Merge 59 min and index build 9 min (card) | `rows.csv` gives 48 min and 17 min with a different phase boundary | both stated in the table |
| `du` sizes | no record in the telemetry | not verifiable here |

### What is not recorded

The run did not record the memory of each worker, the disk use during the merge,
or an ingest on the current design. See
[#1601](https://github.com/tobocop2/lilbee/issues/1601).

## Reading the numbers

**The two rigs answer different questions.** The 2x4090 runs above test behaviour
(one index, resume, no orphans) cheaply. The 8xH100 arms test throughput against
the hand-configured alternative.

**One number was not reproduced.** The 8xH100 box measured 387-391 docs/sec for
both mechanisms, where an earlier 800k run on this hardware recorded 415. Corpus
size does not explain it (a smaller run should be faster, since throughput falls
as a worker's own table grows) and core count matches at 224. The gap is tracked
rather than explained away; the parity claim above does not depend on it.

**Utilisation is the headline.** Even, high utilisation across every card, from a
command with no configuration, is what the feature exists to produce. Mean
utilisation alone can hide starvation, so the busy-window figure (89/87) and the
share of samples where the cards are working (0.76) are reported beside it.
