# Profile validation

How each built-in profile was tested against Default, on what, and what the
result is. Read this page to learn whether a profile helps your kind of
collection.

**Headline: one profile shows a large gain, and only on one kind of input.**
Scanned archive beats Default by 0.49 nDCG@10 on scans whose hidden text layer
is wrong. On clean scans, and for Research papers and Notes and markdown on
their sets, the profile and Default score the same within noise. The Notes
and markdown run used chunk values that the profile no longer sets. The Code
repository profile ingests 23 percent faster on trees with images.

## What was measured

A profile passes when its nDCG@10 is within 0.005 of Default, and it also wins
on ingest time or on a named stratum of queries. Each profile runs on its own
kind of collection, and Default runs on the same collection as the control.

| Profile | What it changes | Set | Files | Queries |
|---|---|---|---|---|
| Scanned archive | `ocr_strategy = scanned_pages`, `layout_detection = true` | scanned: UCSF scans and ViDoRe V3 page images, as image-only PDFs | 999 | 110 human queries |
| Scanned archive | same | scanned-badtext: the same pages with a wrong hidden text layer | 999 | the same 110 |
| Research papers | `layout_detection = true`, `table_extraction = true` | papers: QASPER papers, as PDFs | 1,000 | 731 of 2,922 human questions |
| Notes and markdown | measured with `ocr = off`, `chunk_size = 384`, `chunk_overlap = 64`; the profile now sets only `ocr = off` | notes-r: MS MARCO Document pages written as `.md`, with TREC DL 2019 and 2020 | 6,907 | 544 |
| Code repository | `ocr = off` | SWE-bench Lite: 12 checkouts with images | 29,076 | 12 issue queries |

Sources: the UCSF documents come from the ViDoRe DocVQA set, the human queries
from ViDoRe V3, the questions and evidence from QASPER, and the code tasks from
SWE-bench Lite. MS MARCO Document and the NIST judgments of TREC DL 2019 and 2020
give the notes set. Some of these sets are for non-commercial use. This page
publishes scores only and redistributes no data.

## Method

- **Build:** lilbee 0.6.90b693 (commit `ce1927b3`), with the llama.cpp engine
  1.12032.1 on CUDA. Every row comes from this one build.
- **Embedder:** `nomic-ai/nomic-embed-text-v1.5-GGUF` in every arm.
- **Host:** one NVIDIA L4 (g2-standard-8, spot, 200 GB disk).
- **Arms:** each arm starts from a fresh data folder. Run `lilbee profile apply`
  for the profile, copy the staged files into the documents folder, and run
  `lilbee sync`. Default is the same run with no profile.
- **Stage:** `tools/profile_stage.py` writes the files, `queries.tsv` and
  `qrels.tsv` for each set. The document id is the file stem. Chunk hits fold to
  the file.
- **Run:** `tools/msmarco_run.py --queries --qrels` sends the queries and writes
  the run files. The `rerank` arm is the full pipeline and is the headline. The
  `vec` arm is dense search only.
- **Score:** nDCG@10, R@10 and RR@10 come from a standard TREC scorer. The paired counts
  compare each query across the two arms. A tie is two scores that are equal within 1e-9.
- **Confidence interval:** a 5,000-sample bootstrap of the paired nDCG@10
  difference. A second scorer, written for the review, reproduces every row to
  four decimals.

The cuts to the papers and notes sets (see Limits) were made before any score of
that set was seen.

## Scanned archive

### Scanned (clean scans, 110 queries)

| | Default | Scanned archive |
|---|---|---|
| nDCG@10 (rerank / vec) | 0.7991 / 0.4765 | 0.7927 / 0.4742 |
| R@10 (rerank / vec) | 0.8193 / 0.4052 | 0.7994 / 0.4214 |
| RR@10 (rerank / vec) | 0.9227 / 0.8601 | 0.9394 / 0.8400 |
| Paired wins / losses / ties (rerank) | | 39 / 39 / 32 |
| Ingest | 733 s | 928 s (27 percent slower) |
| Documents / chunks | 999 / 1,360 | 998 / 1,322 |

The rerank difference is -0.0064 nDCG@10 (95 percent interval -0.026 to +0.013).
This is a tie within noise. It is outside the 0.005 band, so the literal pass
rule fails on clean scans.

### Scanned-badtext (wrong hidden text layer, 110 queries)

| | Default | Scanned archive |
|---|---|---|
| nDCG@10 (rerank / vec) | 0.2922 / 0.1623 | 0.7807 / 0.4697 |
| R@10 (rerank / vec) | 0.3368 / 0.1410 | 0.7806 / 0.4140 |
| RR@10 (rerank / vec) | 0.4065 / 0.3321 | 0.9394 / 0.8391 |
| Paired wins / losses / ties (rerank) | | 98 / 4 / 8 |
| Ingest | 364 s | 883 s |
| Documents / chunks | 999 / 2,018 | 998 / 1,344 |

The rerank difference is +0.4884 nDCG@10 (95 percent interval +0.430 to +0.547).
Default trusts the wrong text layer and skips OCR. The profile runs OCR on every
page, so it finds the right text. This is why ingest is slower and the score is
higher.

### Verdict: keep

The profile has one reason to exist, and the bad-text set shows it. On clean
scans it matches Default and ingests slower. It is not known whether the
`layout_detection` setting only costs time on clean scans. A run of `scanned_pages` without
`layout_detection` on both sets would show it. This run is not done.

## Research papers

### Papers (731 queries)

| | Default | Research papers |
|---|---|---|
| nDCG@10 (rerank / vec) | 0.3472 / 0.2380 | 0.3483 / 0.2431 |
| R@10 (rerank / vec) | 0.4637 / 0.2941 | 0.4610 / 0.3037 |
| RR@10 (rerank / vec) | 0.3111 / 0.2212 | 0.3133 / 0.2249 |
| Paired wins / losses / ties (rerank) | | 22 / 25 / 684 |
| Ingest | 1,027 s | 1,060 s (3 percent slower) |
| Documents / chunks | 1,000 / 25,476 | 1,000 / 28,981 (14 percent more) |

The rerank difference is +0.0012 nDCG@10 (95 percent interval -0.002 to +0.005).

Strata, rerank nDCG@10, Default against the profile:

| Stratum | Queries | Default | Research papers | Wins / losses |
|---|---|---|---|---|
| text | 607 | 0.3622 | 0.3642 | |
| mixed | 87 | 0.2716 | 0.2664 | 2 / 7 |
| table | 30 | 0.2354 | 0.2383 | 1 / 0 |
| figure | 7 | 0.4609 | 0.4609 | |

### Verdict: keep, as parity

The profile scores the same as Default. The table stratum is why the profile
exists, and its gain is +0.0029 from one query. That is not enough to claim a
gain at 30 queries. The mixed stratum is slightly lower. This page claims no gain
for Research papers.

## Notes and markdown

### Notes-r (544 queries, proxy)

The measured run used `chunk_size = 384` and `chunk_overlap = 64`. The profile
no longer sets these two values and uses the default chunking. The change
follows this run. The table below describes the run, not the shipped profile.

| | Default | Notes and markdown |
|---|---|---|
| nDCG@10 (rerank / vec) | 0.9478 / 0.9120 | 0.9492 / 0.9178 |
| R@10 (rerank / vec) | 0.9274 / 0.9084 | 0.9256 / 0.9092 |
| RR@10 (rerank / vec) | 0.9576 / 0.9431 | 0.9598 / 0.9468 |
| Paired wins / losses / ties (rerank) | | 34 / 28 / 482 |
| Ingest | 3,064 s | 3,387 s (11 percent slower) |
| Documents / chunks | 6,907 / 61,198 | 6,907 / 79,298 (30 percent more) |

The rerank difference is +0.0014 nDCG@10 (95 percent interval -0.006 to +0.008).

Strata, rerank nDCG@10:

| Stratum | Queries | Default | Notes and markdown | Wins / losses |
|---|---|---|---|---|
| MS MARCO dev | 500 | 0.9614 | 0.9627 | |
| TREC DL 2019 | 22 | 0.8135 | 0.8126 | 9 / 10 |
| TREC DL 2020 | 22 | 0.7728 | 0.7787 | 12 / 9 |

The dense-only arm shows a small gain on the graded sets (+0.04 to +0.05 on
TREC DL), but the pipeline arm does not. The dense-only gain overall is +0.0058,
and the sign test gives p = 0.068. This is too weak to rule on.

### Verdict: drop the chunk values, keep `ocr = off`

The measured profile matches Default on a web-page proxy. It does not match real
notes, and this page claims nothing about real notes. The chunk values cost 11
percent more ingest time and 30 percent more chunks, and no measured gain pays
for them. The owner ruled that the profile drops `chunk_size` and
`chunk_overlap`. The profile now sets only `ocr = off`. The default chunking was
not measured on its own as the profile, so the run above is evidence about the old
chunk values only. On text notes, `ocr = off` changes nothing, so the profile
now acts like Code repository on notes.

## Code repository

The profile turns OCR off, so image files in a checkout are skipped and not read
with OCR. The run used 12 checkouts of three Python projects that hold images
(matplotlib, scikit-learn and sphinx; 29,076 files). Default and the profile each
ingested them, then ran 12 issue-text queries whose answer is one source file.

- Ingest was 23 percent faster, because image files are not read with OCR.
- Retrieval showed no measurable difference at 12 queries.
- Trees without images get no gain.

| Measure | Default | Code repository |
|---|---|---|
| Ingest time (s) | 3,172 | 2,430 |
| Documents / chunks | 21,913 / 210,370 | 17,297 / 205,744 |
| nDCG@10, rerank | 0.2026 | 0.2096 |
| R@10, rerank | 0.5000 | 0.5000 |
| nDCG@10, vector only | 0.0278 | 0.0278 |
| Paired queries, rerank (profile better / worse / equal) | | 2 / 1 / 9 |

### Verdict: keep

The profile keeps its setting. The win is ingest time on trees with images.

## Limits

- **Papers: every 4th query.** The 731 queries are every 4th of the 2,922. The
  strata mix (83 / 12 / 4 / 1 percent for text, mixed, table and figure) matches
  the full set (84 / 11 / 4 / 1). The sample has no bias, but it has little
  power. The table stratum has 30 queries of 114, so it cannot confirm the table
  claim. The next step is a run on all 441 table and mixed queries.
- **Notes: a reduced web-page proxy.** The staged set is 36,051 files, and one
  arm needs 5.5 hours. The measured set holds every 2nd query, the 4,907
  documents that those queries judge relevant, and 2,000 other documents. Each
  query has few real rivals, and the dev score is 0.96, so the ceiling hides
  small differences. The score supports "no loss on a small web-page proxy" and
  nothing about the full set or about real notes.
- **Scanned-badtext: synthetic.** The test replaces 40 percent of the letters and
  digits on every gold page. It leaves the 500 distractor scans alone. The
  direction is certain (the sign test gives p below 0.001 in every stratum). The
  size, +0.49, is an upper bound for a real bad text layer, not an estimate.
- **Scanned: a tie.** The -0.0064 shortfall is inside the noise, and it still
  fails the 0.005 band.
- **Code: 12 queries.** The retrieval result cannot show a difference this small.
  Each checkout has one query. The ingest time comes from one pooled sync of all
  12 checkouts, so there is no time for each project.
- **One run each.** Each arm ran once on one build and one embedder. The model
  and the embedder can change the numbers.
