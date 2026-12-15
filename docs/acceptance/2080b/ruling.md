# Ruling: #2080 chat window (PR #2294): refusal order and history eviction per engine class (design)

Base: 5c5b8d0888835a7b98e34ddc253235e818218dc2 (integration/landing-2026-12 tip). Head measured: 2f3712376a6d8b140cc1549feead55b6ceddd684. No product code.

## Paths for later lanes

- Harness: `acceptance/2080/accept_chat_window.py`, committed on branch design/2080b at `docs/acceptance/2080b/` of /Users/tobias/projects/lb-eng-l-des-2080b. Pins of the base: `docs/acceptance/2080b/pins-chat-window.json`.
- Results: `result-base.rows` (586 rows, 218 red, 0 KEEP red), `result-head-2f371237.rows` (125 red), `result-arms.rows` (ref and five broken arms on both trees). `.rows`, because the repository ignores `*.txt`.
- Run on land3 (ROUND_ENV=round-A-land3.env): `bin/l-des-2080b-take.sh <n>` puts the script and `bin/l-des-2080b-job.sh` in /home/jobs/l-des-2080b and takes a slot. The job records pins at the base tree (/home/jobs/l-des-2080b/base, venv synced there), then runs base, head (worktree /home/jobs/l-des-2080b/head) and the arms. To test a new head: set HEAD in a copy of the job, keep out/pins.json from the base.
- Oracles: tiktoken o200k_base/cl100k_base (larger count is the real count; the stub engine's /tokenize answers with it), a fixed render (role markers plus content plus tools JSON), literal ceil(chars/3) and UTF-8 byte formulas, base pins. Engines are real `LlamaServerClient`s over an httpx MockTransport that records every request.

## The rule

Definitions: budget B = prompt_token_budget(served window, capped reserve). Floor = system messages + tools + newest turn. Character estimate L = ceil(chars/3) + message overhead (the base's estimate; reads at or below the real count for CJK). Bound U = UTF-8 bytes per non-ASCII character + ceil(ASCII/3) (head's estimate). Engine class is static: the chat engine's request profile has a tokenize route (llama, ik_llama, openvino: count) or not (mlx, lemonade, mistral, ovms: no count).

- R1 refusal order. Plain and streamed chat, every class and no engine running: L(floor) > B is refused with context_overflow before any request. Count engine: a floor whose count exceeds B is refused before any chat request; a floor the count fits is sent. A tool chat on a count engine is always counted (base), so its refusal follows the count.
- R2 count engines. U(all) <= B sends everything with no request (no tool chat). Otherwise the kept turns are the L-fit, cut further only as far as the count requires: kept = min(L-fit, most turns the count fits); the sent prompt fits by the count. The history share (half the window, TUI and server) follows the same rule from the base's share estimate, by the count.
- R3 engines with no count route. Refuse when U(floor) > B, with no request; keep turns by U. The sent prompt holds B by the real count.
- R4 unchanged contexts. ASCII rows equal the base on every site and class (kept turns, sources, refusal kind, request counts).

## Expected behaviour

Window 4096, B = 2944, share 2048. Two domains (cooking, astronomy) in each row group. Values are kitchen-domain llama/mlx examples from the result files.

| Site / input | Base (5c5b8d08) | Head (2f371237) | Expected |
|---|---|---|---|
| plain chat, count engine, ASCII floor over by L | refused, 0 requests | refused after count requests, no chat | refused, 0 requests (R1) |
| plain chat, count engine, ja/zh/ru floor over by L | refused, 0 requests | refused after count requests | refused, 0 requests (R1) |
| plain chat, no engine running, floor over by L | context_overflow | not_found (engine missing) | context_overflow (R1) |
| plain chat, count engine, ja/zh/ru floor L <= B < count | sent (real 3256 in 2944) | refused, no chat | refused, no chat (R1) |
| plain chat, count engine, ja/zh/ru floor U > B >= count | sent | sent | sent (R1) |
| plain/stream, count engine, 41 messages ja/zh/ru | 41/41/39 kept, over the window | 10/13/7 kept, fill 0.37/0.48/0.28 | 24/26/28 (min(L-fit, count fit)) (R2) |
| tool chat, count engine, ja/zh/ru | 1/1/24 kept | 10/13/7 | 24/25/27 (R2) |
| plain chat, count engine, de (accented Latin) | 35 | 32 | 35 (R2) |
| history share, count engine, ja/zh/ru | 40/40/36, over the share | 6/10/4 | 18/20/18 (R2) |
| RAG with 6 history messages, count engine, ja/zh/ru | 6/6/6 sent, 3 sources | 0/0/0 sent | 6/6/6 (R2) |
| any site, no-count engine, ja/zh/ru | over the window | within (bound) | within, >= bytes fit (R3) |
| no-count engine, floor L <= B < real | sent | refused, 0 requests | refused, 0 requests (R3) |
| any site, any class, en | pinned | equal to base | equal to base (R4) |
| OPEN Q1: no-count engine, ja/zh/ru floor U > B, real fits | sent | refused | owner |
| OPEN Q2: count engine, plain, English prose floor L > B, count fits | refused, 0 requests | sent after the count | owner |
| OPEN Q3: no-count engine, de history (accented Latin) | 35 kept (L) | 32 kept (U) | owner |

## Open owner questions (no choice made)

- Q1: a no-count engine has only the bound; a CJK floor between the real count and the bound is refused although it would fit. Recommend: refuse (ruling 2080 holds the bound at the hard limit); the measured per-model ratio is the same follow-up as the embed-window gap.
- Q2: base refuses English prose that the count would fit, because ceil(chars/3) over-reads English. Pre-existing. Recommend: keep the base refusal in this PR; a lower-bound pre-check is a follow-up issue.
- Q3: the bound charges each accented Latin letter its UTF-8 bytes on a no-count engine. Ruling 2080 (estimate) R3 said characters below U+0250 keep the base cost. Recommend: follow that ruling (Latin range at chars/3), so de equals the base.
