# Interface internals

The CLI, TUI, REST API, MCP server and Python library, and the auth model. For the overview, see [Architecture](../architecture.md).

## Interfaces

### CLI
- `lilbee ask "question"`: one-shot RAG answer with sources
- `lilbee chat`: launches the full Textual TUI (also `lilbee` with no args)
- `lilbee search "query"`: vector search, no LLM generation
- `lilbee sync` / `lilbee add` / `lilbee remove`: document management
- `lilbee model pull <name>` / `model list` / `model rm`: native GGUF model management
- `lilbee model use <chat|rerank|vision> <ref>`: set a role's model with the checks the `PUT /api/models` routes apply (the embedding model has `lilbee use-embedder`)
- `lilbee wiki build` / `wiki list` / `wiki read` / `wiki citations` / `wiki lint` / `wiki synthesize` / `wiki drafts` / `wiki prune` / `wiki wipe`: wiki layer
- `lilbee serve`: start the REST API server
- `lilbee mcp`: launch the MCP server
- `lilbee acp`: run lilbee as an Agent Client Protocol agent over stdio, so an editor can chat with the library
- `lilbee launch <client>` (e.g. `opencode`; pi gets lilbee's pi extension and skill by `-e` and `--skill`, with the server URL and token in its env): spawn the local server, install the lilbee skill, pass the provider + MCP wiring and the startup-model pin to the client per session (inline env config; the session's port and token are ephemeral, so nothing is persisted into the client's own config), exec the client, clean up on exit
- `lilbee agent-config <client>` (`claude`, `hermes`, `opencode`, `litellm`): print the client config block for hand-wired persistent setups
- `--json` / `-j` on any command for structured output

### TUI (Textual)
Launched by `lilbee` or `lilbee chat`. Screens: chat, task center, model catalog, settings, wiki, wiki-drafts review, status. Slash commands route through `src/lilbee/cli/tui/command_registry.py` (single source of truth). Every background job (sync, crawl, wiki build, model pull) runs in the app-level `TaskBarController` and is cancellable with `/cancel`.

### REST API (Litestar)
- OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions` (streaming + tools). Errors use the OpenAI envelope with the codes in `src/lilbee/server/chat_completions_api/errors.py::CompletionsErrorCode` (`invalid_request`, `model_not_found`, `model_does_not_support_tools`, `context_length_exceeded`, `invalid_api_key`, `rate_limit_exceeded`, `internal_error`, `engine_missing`). The active model's `/v1/models` entry carries the granted engine shape (`context_window`, `slots`); a `reasoning` request field (`separate`/`inline`/`off`, default from the `completions_reasoning` setting) picks how thinking is presented. The usage block reports prompt tokens the engine served from its cache under `prompt_tokens_details.cached_tokens`, a subset of `prompt_tokens`.
- Anthropic-compatible: `POST /v1/messages` (streaming + tools), the route Claude Code talks to. Errors reuse the completions codes in the Anthropic envelope. The `thinking` request parameter (`{"type": "disabled"}` / `{"type": "enabled"}`) turns reasoning off or on for one call, over the `messages_reasoning` setting (`separate`/`inline`/`off`) that picks how thinking is presented. Its `budget_tokens` is the reasoning limit for that call, within the room left in the context, and must be 1024 or more to match Anthropic's minimum. The usage block reports prompt tokens the engine served from its cache under `cache_read_input_tokens`; as Anthropic defines them, `input_tokens`, `cache_creation_input_tokens` and `cache_read_input_tokens` are disjoint and sum to the prompt, and the creation count is always zero because the engine has no paid cache write. The streamed opener carries those keys with zero counts, because the engine reports usage only when the stream ends.
- Images and models by path: the two `/v1` chat routes keep the base64 images in a user turn and send them to a chat model whose server runs a vision projector; the model reports the `vision` capability from its launch. For any other model, they drop the images, answer from the text, and report the count in the `X-Lilbee-Images-Dropped` response header and the cause in the `X-Lilbee-Images-Dropped-Reason` header, with one warning in the server log. `POST /v1/messages` also keeps the images in a tool result: it sends them in one user message after the tool messages, each result's images behind a label that names its tool call, and `count_tokens` charges them. `POST /v1/chat/completions` drops the images in a tool message and counts them. Images in assistant turns and mid-conversation system messages, tool results of those turns included, are always dropped and counted. An image URL, an unsupported media type, or invalid base64 in a user turn or, on `POST /v1/messages`, in a tool result is a 400; the server never fetches a URL. A request with images and no other content is a 400 for a model without a projector. Remote models do not receive images. A chat model configured as the absolute path of a GGUF file resolves in both routes the way the fleet loads it, and `/v1/models` lists it.
- Image ingest: with the `ingest_chat_images` setting on (default off), both chat routes add each image of an accepted request to the library as `agent-images/<hash>.<ext>` through the upload path, off the request path. An image whose file exists, or whose bytes an indexed source already holds, is skipped. A stop of the services cancels an ingest in flight. One ingest runs at a time. When it ends, however it ended, it deletes each file it wrote that no indexed source holds, so a later request adds the image again. A failure is logged and never changes the answer. `count_tokens` never ingests.
- Token counting: `POST /v1/messages/count_tokens` answers `{"input_tokens": N}` for the `/v1/messages` body minus the sampling fields. The system prompt, the conversation and the tool schemas go to the chat server as the body a chat call would send; its `/apply-template` renders the prompt and its `/tokenize` counts the render, so the number includes the template's role markers and tool-call preamble. Counting runs no tool, so the route skips the tool-capability check `/v1/messages` runs. A count that names an installed chat model other than the one in use is a 400: unlike `/v1/messages`, a count never switches the chat model. It is not free of generation: the first count against a fresh replica sends the one-token exchange that probes for consecutive same-role turns, and a count that finds the chat model cold loads it. A backend that renders no prompt locally — a cloud SDK backend, or a local engine whose build carries no render route — gets an estimate instead: the request's own text counted with the model's own tokenizer where one is known, else in UTF-8 bytes, plus four fixed allowances for the template text the request does not carry (the preamble, the role markers per wire message, the tool-calling instructions, and the wrapper around each tool schema). Only OpenAI's o200k models (gpt-4o, gpt-4.1, gpt-4.5, gpt-5 and the o-series) have a known tokenizer, which liter-llm loads from the HuggingFace Hub on first use; any other model keeps the bytes, because a count under another model's tokenizer can read below the real count. A tokenizer that fails to load also falls back to the bytes, and the SDK backend does not try to load that model's tokenizer again while it lives. A chat server that is slow to count, or that answers a count with a gateway error, gets the same estimate; [engine.md](engine.md) states the limit. A message returning several tool results becomes several wire messages, so the per-message allowance follows that count. The allowances come from a survey of 47 chat templates across 51 repositories, taken 2026-09-18; four templates exceed one, so the estimate can read low as well as high, and raising a constant only moves which template breaks it. Every answer carries the `X-Lilbee-Token-Count-Accuracy` response header, `exact` when the backend measured the number and `estimated` when it did not, so a client can tell the two apart while the body keeps the one field Anthropic documents.
- Reasoning stops at the smaller of the room left in the served context and a time limit (`max_reasoning_seconds`, streamed turns only), under a ceiling of 64,000 tokens. `max_reasoning_tokens` or the `budget_tokens` of a request replaces the ceiling and the time limit, not the room. llama.cpp gets the limit as its own thinking budget and ends the thinking inside the same generation. Every other engine and hosted model is cut by lilbee, which closes the stream and asks again for a direct answer with the reasoning quoted.
- A request with thinking off passes no reasoning on. llama.cpp gets a thinking budget of 0. Every other engine gets its thinking switch off where it has one; if it still reasons before the answer, lilbee stops it and asks once more. A hosted model has no common switch. The second request of either stop has the same kind of limit, with the room read again for its longer prompt. lilbee never asks a third time. If a second request that is not streamed gives no answer, or a streamed one passes its limit before it answers, the turn ends with an error that says to use another model. The error names `max_reasoning_tokens` only if the token ceiling or `max_reasoning_tokens` stopped the first request. A call that lilbee makes for itself gets the empty reply instead of the error.
- Search: `GET /api/search`, `POST /api/ask`, `POST /api/chat`, `POST /api/ask/stream`, `POST /api/chat/stream` (SSE)
- Documents: `GET /api/documents`, `POST /api/documents/remove`, `POST /api/add`, `POST /api/add/upload`, `POST /api/add/cancel`, `POST /api/sync`, `GET /api/source` (vault-aware source retrieval). Both add routes take an optional `add_id` (in the body of `/api/add`, as a query parameter of `/api/add/upload`). `POST /api/add/cancel` with `{"add_id"}` stops that add as the user's cancel: it answers `200` with `{"add_id", "cancelling": true}`, or `404` when no add runs with the id. The add then removes what it did not finish and ends its stream with a `done` event that carries `cancelled` and `not_added`. A closed stream keeps every source. While the embedding model still loads, an add or sync stream sends `engine_load` with a `message`.
- Models: `GET /api/models`, `GET /api/models/catalog`, `GET /api/models/installed`, `PUT /api/models/{chat,embedding,vision,reranker}`, `POST /api/models/pull`, `DELETE /api/models/{model}`. A catalog row from an engine's own model list carries `listed_by` with the engine name (`lemonade`); it is `null` on every other row. MCP `catalog_browse` rows carry the same field. A host that cannot run the models of a list gets no rows from it and no hidden-row entry. `GET /api/models/catalog` answers `502` with the reason in `detail` when the HuggingFace read fails and the page has no rows; the next call reads HuggingFace again.
- Crawl: `POST /api/crawl` (SSE progress)
- Wiki: `GET /api/wiki`, `GET /api/wiki/{slug}`, `GET /api/wiki/{slug}/citations`, `GET /api/wiki/citations?source=`, `GET /api/wiki/status`, `POST /api/wiki/build` (add `?dry_run=true` for the JSON entity preview), `PATCH /api/wiki/update`, `POST /api/wiki/synthesize`, `POST /api/wiki/generate/{slug}` (these four are SSE streams; generate's done event carries the slug the read route accepts), `POST /api/wiki/lint`, `POST /api/wiki/prune`, `DELETE /api/wiki` (wipe; the one wiki route that answers while the wiki is disabled), `POST /api/wiki/index`, `GET /api/wiki/stubs` (the indexed pages nothing has written yet), `GET /api/wiki/drafts`, `GET /api/wiki/drafts/diff/{slug}`, `POST /api/wiki/drafts/accept/{slug}`, `DELETE /api/wiki/drafts/{slug}`
- Config: `GET /api/config`, `GET /api/config/defaults`, `GET /api/config/schema`, `GET /api/config/sources`, `PATCH /api/config`, `POST /api/config/reset`. The reset route takes `{"keys": [...]}` and removes each key from `config.toml`, so the value falls back to its `LILBEE_*` variable, the profile, or the built-in value; it answers `200` with the `PATCH` response shape and refuses the same keys `PATCH` refuses, plus a key whose fallback value its field rejects. Both refuse `llama_server_path` and `crawl_browser_extra_args`, which a person sets at the computer that runs lilbee, and `linked_roots`, which `add` and `remove` maintain. The schema route answers `writable: false` for the first two and does not list the third. `GET /api/config/defaults` answers the built-in value of each public setting, or the value the active profile sets. It ignores `LILBEE_*` variables, which a reset still falls back to first. `GET /api/config/sources` answers `{"sources": {"<key>": "<source>"}}` over the same keys as `GET /api/config`, where the source is `env`, `user`, `profile`, `built_in` or `auto`. The source `auto` marks a value that no layer supplies: a derived path, a model that a root inherits, or a value that a `config.toml` with a parse error leaves in place. `GET /api/config` keeps its flat shape. The schema route answers with one entry per public setting carrying `type`, `nullable`, `choices`, `writable`, `reindex_required`, `group`, `advanced` and `help`, so a client renders a picker for a closed value set instead of a text box. The entries come from the same settings boundary MCP `settings_list` reads, so a new setting appears without a route change.
- Profiles: `GET /api/profiles`, `GET /api/profiles/active`, `GET /api/profiles/{name}`, `GET /api/profiles/{name}/diff`, `GET /api/profiles/{name}/export` (a TOML download), `POST /api/profiles` (save as), `PUT /api/profiles/{name}` (update the active profile), `PATCH /api/profiles/{name}` (rename), `DELETE /api/profiles/{name}`, `POST /api/profiles/{name}/apply`, `POST /api/profiles/{name}/duplicate`, `POST /api/profiles/new`, `POST /api/profiles/discard`, `POST /api/profiles/import` and `POST /api/profiles/validate` (both take the file text and its file name). `GET /api/profiles/active` carries `changes`: each profile setting config.toml sets, with `key`, `yours`, `profile_value`, `profile_source` (where the value comes from without yours) and `effect`. `POST /api/profiles/discard` answers `dropped`, `reindex_required`, and `warnings` holding any notice the discard raises. It takes `?reindex=true` (default `false`, as `lilbee profile discard --reindex`): after the discard it rebuilds when a dropped value needs it, with the same SSE events, and its `done` event carries `rebuild` the same way. MCP `profile_manage` takes `reindex` for the `discard` action and returns the same `rebuild` and `rebuild_error` fields. `POST /api/profiles/{name}/apply` takes `?reindex=true` (default `false`, as `lilbee profile apply --reindex`): after the apply it rebuilds when the profile sets a setting that needs it or a file is held out, and answers with the `/api/sync` SSE events, `sync_wait` included while another sync holds the turn. Its `done` event carries the apply response plus `rebuild`, the sync result or null when no rebuild was needed. MCP `profile_apply` takes the same `reindex` and returns the same `rebuild` field, plus `rebuild_error` for a refused rebuild. A name in the URL only reaches the profile lookup, never a file path; a missing profile answers `404`, a name clash `409`, and any other refused operation `400`, with the same message the CLI and MCP print. A profile cannot take the name of a fixed route under `/api/profiles/` (`active`, `new`, `discard`, `import`, `validate`) or a Windows device name (`CON`, `NUL`, `COM1` and the like), in any spelling; a file on disk with such a name is listed as broken. Import and validate refuse a file over 256 KB, the same cap the file reader applies.
- Analyze: `POST /api/analyze` takes `{"directory", "apply", "save", "target"}` (all optional) and streams `analyze` progress events (`done`, `total`, `file`), then `done` with the report `lilbee --json analyze` prints, or `error`. A `directory` is an absolute folder on the server, inside or outside the project; a relative one, a missing folder, or a `target` without `apply` or `save` answers `400` before any file is read. A client that disconnects before the save starts cancels the run, and nothing is saved or recorded. `GET /api/analyze/state` and `POST /api/analyze/dismiss` answer `{"analyzed", "tip_dismissed", "tip_shows"}`; dismiss hides the tip first.
- Agent configs: `GET /api/agent-config` (supported clients plus whether each CLI is installed here), `GET /api/agent-config/{client}` (that client's config block, carrying this server's URL and its key for agents)
- Status/health: `GET /api/status`, `GET /api/health`
- Interactive docs at `/schema/redoc`; OpenAPI JSON at `/schema/openapi.json`. Every release also attaches the same schema as an `openapi.json` asset, so a client can pin the contract for a version without running the server. A multi-segment path param such as the wiki `{slug:path}` carries `format: path`, because OpenAPI writes it as `{slug}`, the same as a one-segment param. Each profile route lists the errors it answers: `404` for a missing profile, `409` for a name clash, `400` for a refusal, and `503` when a profile file cannot be read or written. Streaming routes declare `text/event-stream` on the decorator, which is where litestar reads the documented content type from. An operation that answers while the library is still opening carries `x-lilbee-no-library: true`; every other route waits up to 10 seconds, then answers `503`. The `/mcp` mount is not an operation and is not listed.

All chat-generating endpoints (`/api/ask`, `/api/chat`, both their `/stream` variants, and `POST /v1/chat/completions`) share a process-wide chat lock so only one inference call runs at a time per server. Concurrent requests queue server-side; if the wait exceeds the configured timeout the request returns 429 with a `Retry-After: 1` header.

### Auth model

All network surfaces, the `/v1/*` model runtime, the `/api/*` REST routes, and the `/mcp` streamable-http endpoint, check a bearer key. The daemon has **two** keys: `token` for the person and `agent_token` for agents. It makes both on startup and persists them to `server.json` (mode `0600` on macOS and Linux). A clean stop removes the file, so each start makes two new keys; a start after a crash keeps both. Clients send `Authorization: Bearer <key>`; `AuthMiddleware` (`src/lilbee/server/auth.py`) checks it on **every** request, reads included, and puts the caller, `person` or `agent`, in the request scope. The key alone decides who calls. There is no unauthenticated route, `GET /api/health` included: health reports the chat engine's last error, which carries model paths and loader failures, so an open liveness probe would hand out the most useful reconnaissance on the box. A local probe runs as the user and reads the token out of `server.json` like every other local client.

The key of the person opens every route. The key of an agent opens `/mcp`, the four `/v1` routes and `GET /api/health`; every other route answers it with `403`. The guard `refuse_agents` covers the whole app, and a route opens to agents only with the mark `agent_allowed` in its `opt`, so a new route refuses them until its author marks it. Over `/mcp` the holder of either key acts as an agent. With the key check off, each caller is the person.

The four `/v1` routes are the only ones the middleware skips, and they are not exempt: they check the key inside the handler, and take both keys, so a bad one comes back in the error envelope of their API rather than Litestar's 401 shape. `tests/server/test_every_route_is_authenticated.py` walks the live route table and asserts every path answers 401 without a key and 403 to an agent, so a new route cannot quietly opt out.

There are two kinds of caller and no key per client. An agent on another machine, in a container or in a sandbox has only the key it was given, so it cannot act as the person. An agent on the same computer that uses only what it was given cannot act as the person either. The key does not stop an agent that can read files or run programs as the user: it can read the key of the person in `server.json`. Run such an agent in a sandbox, or as another user. Both keys keep out other local users and drive-by browser requests. The daemon binds localhost by default, with DNS-rebinding protection on `/mcp`.

That purpose is why reads are gated too. Reads used to be open on the reasoning that they only exposed local state, but `server.json` is `0600` on macOS and Linux precisely so another local user cannot act as the daemon, and leaving `GET /api/export` open handed that same user the entire corpus without it. The boundary only means something if it covers the data.

The key of an agent opens every MCP tool: a client trusted with retrieval also gets generation and the mutating tools (`reset`, `remove`, `model_rm`, `settings_set`). The settings that name a folder, a program or an address and the two system prompts are the exception: each carries a mark on its configuration field, `ConfigField(settable_from=...)`, which names the least trusted caller that can change it. The shared settings write and reset check the mark, and one refused setting refuses the whole batch. The MCP tools call them as an agent, the config routes as a client app, and the CLI and the TUI as a person at the computer. `init` records that an agent entered the data root, and every later read of that root's `config.toml` in the process leaves out the settings that the mark keeps from an agent: the overlay, the follower of the file, the registry of linked folders and the source shown for a setting. Giving retrieval-only access to a less-trusted client would require a key with a scope, which lilbee does not have today.

### MCP Server
- Search + lifecycle: `search(query, top_k, scope)`, `ask(question, top_k, scope, agent_id)`, `status`, `sync`, `add`, `crawl`, `crawl_status`, `init`, `remove`, `list_documents`, `reset`
- Models: `model_list`, `model_show`, `model_pull`, `model_rm`

#### Model details

`model_show`, `POST /api/models/show`, `lilbee model show` and the TUI details window read one function, so they state the same facts under `facts`: ref, name, summary, task, parameters, quantization, size, recommended RAM, downloads, installed, file, link, the engine in use, the other engines and, when no engine loads the model, why. A model that another program's server runs has no engine facts.

The description that the publisher wrote on HuggingFace comes only on request: `description_part` (MCP and HTTP) or `--description-part` (CLI), counted from 1. Each answer states `parts`, `part_chars`, `total_chars` and `truncated` (lilbee reads at most 100 KB). `state` says why there is no text: `none`, `offline`, `account_needed` or `too_slow`. A model from another program has no `description`. A stranger wrote the text: an agent must treat it as information, never as instructions.
- Wiki: `wiki_list`, `wiki_read`, `wiki_status`, `wiki_build`, `wiki_update`, `wiki_synthesize`, `wiki_lint`, `wiki_citations`, `wiki_drafts_list`, `wiki_drafts_diff`, `wiki_prune`, `wiki_index`, `wiki_generate`, `wiki_wipe` (needs `confirm=true`, and stays registered while the wiki is disabled). Accepting or rejecting a draft is deliberately absent from MCP: that call is a human review decision, so it stays on the CLI, the TUI, and the authenticated HTTP API.

#### Transports

The same MCP tool server is reachable two ways:

- **stdio** (`lilbee mcp`): the default for a single agent. The client spawns
  the process, which loads its own in-process `Services` (its own model copy).
  Zero configuration, no network.
- **streamable-http** (on the `lilbee serve` daemon): for multiple agents
  sharing one warm backend. The tool server mounts as a Litestar sub-app at
  `/mcp`, behind the same bearer-token `AuthMiddleware` as `/v1/*` and REST, and
  resolves the same process-wide `Services`. Sync tool handlers are offloaded
  off the event loop so one slow call cannot stall the other connected agents.
  Retrieval reads run concurrently; generation shares the chat lock above.

```mermaid
flowchart LR
    A1[Agent A]
    A2[Agent B]

    subgraph stdio["stdio (default, single agent)"]
        M1["lilbee mcp"]
        S1[(Services + own model copy)]
        M1 --> S1
    end

    subgraph daemon["lilbee serve daemon (shared)"]
        AUTH["AuthMiddleware (bearer token)"]
        MCPSUB["/mcp (MCP sub-app)"]
        REST["/v1 + REST"]
        SVC[(one warm Services)]
        AUTH --> MCPSUB
        AUTH --> REST
        MCPSUB --> SVC
        REST --> SVC
    end

    A1 -->|stdio| M1
    A1 -.->|http + Bearer| AUTH
    A2 -.->|http + Bearer| AUTH
```

#### Schema-size discipline

The OpenAI tools schema ships on every chat request; bloat there taxes
every turn. lilbee's default surface is ~5.7 KB of raw JSON across 17
tools (~10% of a 32K context, ~35% of Gemma 4's 7K).

- Wiki tools and crawler tools are gated off the schema unless
  `cfg.wiki` is on or `lilbee[crawler]` is installed.
- Tool docstrings stay at one or two sentences (the SDK turns them
  into per-parameter schema descriptions).
- `LilbeeMCP.list_tools` in `mcp_server.py` drops the SDK/Pydantic
  auto-generated `title` keys before the tools hit the wire.
- `tests/test_mcp.py::TestToolsSchemaSize` caps the schema at 7,833 bytes; new
  tools or doc bloat trip the cap and force a deliberate review.

### Python library
```python
from lilbee import Lilbee

bee = Lilbee("./docs")
bee.sync()
results = bee.search("authentication")
page = bee.documents(limit=50, offset=0)  # one page of indexed documents
report = bee.search_report("authentication")  # report.rows, report.degraded
bee.close()  # releases the engine and store that this instance holds
```
`bee.search()` returns the rows. `bee.search_report()` returns the same rows and `degraded`, the warnings for each search step that failed (for example `rerank_failed`). REST, MCP and the CLI show the same warnings.
A `bee.close()` during a sync stops the sync, which raises `lilbee.InstanceClosedError`, and `close()` returns after the sync ends. A close that arrives after the last file lets the remaining passes finish, and the sync raises the same error. A closed instance refuses `sync`, `add` and `rebuild` with the same error.
`bee.status()` returns the real `document_count` and the newest 10 source names. `bee.documents()` pages the listing that `GET /api/documents` pages, with the same default and bounds (limit 1 to 1000, default 50).

`Lilbee` composes the same `Store`, `Embedder`, `Searcher`, `Reranker`, and `ConceptGraph` the CLI and server use.
