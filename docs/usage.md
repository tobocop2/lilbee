# Usage Guide

> **There are two recommended ways to use lilbee.** Run `lilbee` for the TUI if
> you're the one driving; wire it into your agent over MCP if an AI agent is.
> Both cover the everyday workflow: pick models, index files, search, chat,
> manage the wiki. You should not normally need to touch a CLI flag, an
> environment variable, or `config.toml` by hand for either path.
>
> Everything in [Reference for advanced users](#reference-for-advanced-users)
> further down (CLI commands, the HTTP server, env vars, the config file) is
> for users who need to drive lilbee from outside those two paths: CI, scripts,
> headless boxes, custom integrations. Skip past it unless that's you.

- [The TUI](#the-tui)
  - [First run](#first-run)
  - [Adding documents](#adding-documents)
  - [Search vs Chat mode](#search-vs-chat-mode)
  - [Model bar](#model-bar)
  - [Catalog screen](#catalog-screen)
  - [Settings screen](#settings-screen)
  - [Slash commands](#slash-commands)
  - [Task Center](#task-center)
  - [Wiki](#wiki)
- [Agent integration (MCP)](#agent-integration)
- [Per-project libraries](#per-project-libraries)
- [Keeping files out of the index](#keeping-files-out-of-the-index)
- [Cloud models](#cloud-models)
- [Reference for advanced users](#reference-for-advanced-users)
  - [CLI commands](#cli-commands)
  - [HTTP server](#http-server)
  - [Data locations](#data-locations)
  - [Config file (config.toml)](#config-file)
  - [Environment variables](#environment-variables)
  - [Settings reference](settings.md)
  - [Optional extras](#optional-extras)
  - [Cross-encoder reranking](#cross-encoder-reranking)
  - [Semantic chunking](#semantic-chunking)
  - [OCR](#ocr)

---

## The TUI

`lilbee` (no args) launches the full Textual app: streaming chat with clickable
citations, a model bar, a Task Center for background jobs, and screens for the
catalog, settings, and the generated wiki.

Press `?` at any time for the keybinding cheat sheet, `Ctrl+P` for the Textual
command palette, and `/help` for the slash-command catalog. Every action lilbee
can take is reachable from one of those three.

### Terminal recommendations

The TUI is a full-screen Textual app. It runs everywhere, including macOS
Terminal.app, plain xterm and over SSH: every screen, panel and key works the
same, and nothing is hidden on a lesser terminal.

Two things adapt to what the terminal can do, both detected automatically.
Panel edges are drawn with partial-block glyphs, which only tile seamlessly in
fonts that draw them cell-exact, so a terminal that does not gets box-drawing
edges instead. And a terminal with 24-bit "true color" shows the themes as
designed, while a 256-color one has no dark tinted colors to offer, so surfaces
come out as neutral greys and the tint shows only in the accents. Layout,
contrast and layering are the same either way.

- **Give it room.** The model bar and layout want about 100 columns; narrower
  and panels start to wrap.
- **Over SSH is fine,** but redraws are only as fast as the link, so a laggy
  connection makes scrolling and model switches feel heavier than they are.
- **One multiplexer layer, not two.** tmux and screen work well. Nested tmux (a
  local tmux, then SSH into a second tmux on the remote) is the one setup to
  avoid: two multiplexers fight over the same escape sequences and mangle
  box-drawing and the cursor. Attach to the remote session directly, or start
  lilbee outside the inner tmux.
- **Want the full palette over SSH?** SSH does not forward `COLORTERM`, so a
  remote lilbee uses 256 colors even when you are sitting in a truecolor
  terminal. If your local terminal really does render 24-bit color (iTerm2,
  kitty, WezTerm, Ghostty, Windows Terminal), forward it: `SendEnv COLORTERM` in
  `~/.ssh/config` plus `AcceptEnv COLORTERM` in the server's `sshd_config`.

  Do not do this from macOS Terminal.app. It sets `COLORTERM=truecolor` while
  being unable to draw 24-bit color, and lilbee only knows to ignore that claim
  by reading `TERM_PROGRAM`, which SSH does not forward either. Forwarding
  `COLORTERM` from Terminal.app tells the remote to send color the terminal
  will render as garbage. Left alone, SSH from Terminal.app is already correct.

### Tabs

The strip at the top has one tab for each screen. The open tab is a raised block
with a stripe on its left. Each tab shows a number, and `Alt` with that number
opens it. `[` and `]` move to the tab before and after. A click opens a tab too.
The Tasks tab shows the number of tasks that run.

On macOS, `Alt` is the Option key. A terminal with the kitty keyboard protocol
(kitty, Ghostty) opens a tab from a text field too. Other terminals, on macOS and
Linux, type a symbol in a text field. Press `Esc` to leave the field first. On some keyboard layouts a plain key types one of these symbols, for example `£` on a UK keyboard, `§` on a German one and `¡` on a Spanish one. Outside a text field that key opens a tab. On a terminal with fewer than 30 rows, the raised
edge of the tabs is not drawn.

### First run

A fresh install opens on the model catalog. lilbee checks the models
it shows first, and the fit chip of a card says whether the model runs on this
machine: `fits`, `tight` or `won't run`. A card that says `not checked`, or has no
chip, is checked when you move to it. A check that fails for a passing reason (no
connection, a timeout, a rate limit or a server error) is made again after 30, 60, 120
and 300 seconds. The waits start again when you leave the catalog for another screen
and come back. A model that HuggingFace does not have or does not let you read is not
retried. The terminal app asks before it downloads a model that does not run here.
Pick a chat model and pull it; the
first model you install becomes the active one, and a toast tells you chat is
ready. A model that you pull from the command line, the HTTP API or MCP is also
set when its role has no model, and the command says so. A pull never replaces a
model that is already set. A pull with `--source remote` sets no model, because
the external server owns that model. Models pulled earlier from the CLI are
adopted automatically, and that launch lands straight in chat.

An embedding model works the same way, but nothing asks for one up front. The
first feature that needs one (Search mode, `/remember`, indexing) sends you to
the catalog's embedding tab.

After that you're in chat. `/add` indexes documents, `/crawl` indexes a website
(crawler extra required), `/settings` opens the settings tabs.

### Adding documents

Press `/add` to add files, directories, or web pages. Paths tab-complete; the
job runs in the Task Center, so you can keep chatting while indexing happens.

If a file with the same name is already indexed, `add` skips it. To re-index in
place, remove the document first with `/delete name`, or pass `--force` from
the CLI.

Adding a code repository pulls in more than you want? See
[Keeping files out of the index](#keeping-files-out-of-the-index).

### Search vs Chat mode

The bar above the prompt has a two-state pill that toggles between **Search**
and **Chat**. F3 flips it.

- **Search** (default). Every prompt goes through document retrieval first.
  Relevant chunks are passed to the chat model as context, and the
  reply ends with a Sources block of clickable citations. If retrieval finds
  nothing usable, lilbee says so plainly instead of answering from the
  model's general knowledge; switch to Chat mode when you want an
  off-corpus answer.
- **Chat.** Retrieval is skipped entirely; the model answers directly from
  whatever it already knows. Useful for conversational follow-ups that don't
  need your library, or for talking to a model when you haven't indexed
  anything yet.

The toggle is disabled and forced to Chat when no embedding model is
configured (Search has nothing to search against).

### Model bar

The bar above the prompt shows what's active for chat and embedding, plus the
mode toggle:

```
Chat [Qwen3 0.6B]   Embed [Nomic v1.5]   [Search | Chat]
```

The chat and embedding labels are searchable pickers. Click one (or focus it
with Tab and press Enter) to open a modal with a search input above a
virtualized list of every model that role can use. Type to filter; Enter picks
the highlighted row; Escape cancels. The active model's display label sits on
the button at all times so you can see what's loaded without opening the
picker.

The pickers list everything the role can run: native GGUFs you already have
installed plus, when the `providers` extra is installed and an API key is set,
whatever the SDK backend exposes for that provider. There is no separate
"local-only" picker; routing happens automatically once the model is selected.

### Catalog screen

`/models` (or `/m`, `/catalog`) opens the catalog. The top of the screen has
two sub-tabs:

- **Local.** Everything you can run on this machine. Native GGUF models from
  the developer's picks, the full HuggingFace catalog browsable by task and
  size, and any locally-running OpenAI-compatible backend that exposes models
  on its REST endpoint. Toggle between a card grid and a dense list view;
  both share the same search box. Pulling a model installs it; selecting an
  installed model assigns it to the matching role. Press `i` to open the
  details of the selected model, or click the `ⓘ` that shows on the card or
  row under the mouse. For a model from HuggingFace the window also reads the
  description that its publisher wrote: `Space` and `b` page through it.
  lilbee writes the text again from its parsed Markdown, without images, HTML
  tags or characters that do not show on screen. If the window would still read
  one of those from the result, the description shows as code, where it stays
  literal, and the listing summary follows the same rule. A description with
  very long or deeply nested lists, or very many links, brackets or comments, shows as code
  too. lilbee reads at most 100 KB of a description and opens only `http` and
  `https` links, when you click them. The window draws at most 600 blocks and
  1000 lines of it and says so when it cuts. A ref, file or path with a
  character that does not show on screen is drawn with that character written
  as an escape, such as `\x1b`. `--json`, MCP and HTTP give the exact name.
- **Frontier.** Cloud chat models grouped by provider (Anthropic, Gemini,
  OpenAI, and so on). Only appears when at least one provider API key is
  configured, either via the Settings screen's API-Keys tab or the
  provider's standard environment variable. The list shows whatever the
  provider's SDK exposes for that key with no curation on lilbee's side.
  Selecting a row makes that model the active chat model and routes
  subsequent prompts through the cloud provider; a persistent warning
  appears in the model bar so it's clear when chunks are leaving the
  machine.

### Settings screen

`/settings` opens a tabbed settings editor. Every value persists to
`config.toml` (see [Config file](#config-file)); the equivalent env vars
override individual values at runtime without touching the file.

Tabs for features that aren't installed are hidden, not greyed out:

- **API-Keys** appears only when the `providers` extra is installed.
- **Crawling** appears only when the `crawler` extra is installed.
- **Wiki** appears only when the wiki layer is enabled
  (`wiki = true` in `config.toml` or `LILBEE_WIKI=1`).

Install the relevant extra (or flip the wiki flag) and the tab shows up on
the next visit.

### Slash commands

All slash commands available from the TUI. Slash commands and paths
tab-complete; `/help` opens the same catalog live.

| Command | Aliases | Description |
|---------|---------|-------------|
| `/model [name]` | | Switch chat model. No args opens the catalog picker; with a name, switches directly or prompts to download |
| `/models` | `/m`, `/catalog` | Browse the full model catalog |
| `/add [--ocr MODE] [--ocr-timeout SECONDS] <path>` | | Add a file or directory to the index (tab-completes paths). The options set the OCR mode and the per-page OCR timeout for this add |
| `/sync [--ocr MODE] [--ocr-timeout SECONDS]` | | Sync the documents directory into the index. The options set the OCR mode and the per-page OCR timeout for this sync |
| `/crawl [url]` | | Crawl a URL. No args opens a dialog |
| `/engine [subcommand]` | | Show the engine of each role (`roles`), list the installed builds (`list`), remove one (`remove NAME VERSION BACKEND`), or choose it (`use ROLE MODEL ENGINE`, `prefer ENGINE`); add `--yes` to confirm a change that can make the index vectors unusable |
| `/preset <subcommand>` | | List, add, edit or remove server presets (edit opens a dialog) |
| `/delete <name>` | | Remove a document from the index |
| `/prune-ignored` | | Drop indexed documents a `.lilbeeignore` now excludes |
| `/rebuild` | | Re-index the documents directory from scratch (asks for confirmation) |
| `/export <path>` | | Export a per-page text dataset (parquet or jsonl) |
| `/import <path>` | | Import a per-page text dataset, then re-embed it |
| `/remove <name>` | | Remove an installed model |
| `/wiki` | | Open the generated wiki |
| `/remember <text>` | | Save a memory (prefix with `pref:` for a preference). Needs memory enabled |
| `/memories` | | Browse, delete, or share saved memories |
| `/settings` | | View or change settings |
| `/set <key> <val>` | | Change a setting (e.g. `/set temperature 0.7`); a list setting takes one item, so use Settings for more |
| `/profile [name]` | | Switch the settings profile. No args opens the Profile tab in Settings |
| `/analyze [dir\|report\|off]` | | Recommend a profile for your documents or a folder. `report` opens the last report; `off` hides the analyze tip |
| `/theme <name>` | | Switch theme |
| `/status` | | Show indexed documents and config |
| `/login <token>` | | Log in to HuggingFace |
| `/sessions` | | Toggle the sessions drawer |
| `/fork` | | Branch this conversation after an answer you pick from a picker listing answers newest first; the fork opens with an empty input. With no answer yet, there is nothing to fork |
| `/export-chat [path]` | | Export this conversation as markdown. No path writes `<title>-<id>.md` in the current directory; a directory gets that name inside it |
| `/clear` | | Clear chat history |
| `/cancel` | | Cancel active operations |
| `/reset` | | Factory reset (asks for confirmation) |
| `/version` | | Show lilbee version |
| `/help` | `/h` | Show available commands |
| `/quit` | `/q`, `/exit` | Exit |

A spinner shows while waiting for the first token from the LLM.

### Task Center

Background jobs (sync, crawl, wiki build, model pull) appear in the Task
Center with live progress. `/cancel` cancels the active operation. The TUI
stays responsive throughout; each inference role (chat, embed, rerank,
vision) runs in its own subprocess so a stuck model doesn't lock the chat.

A finished sync or add shows one of three colours. Green means every file was
indexed in full. Amber means the task indexed files, and some files were partly
read or skipped. Red means a file failed, or the sync itself stopped with an
error. Press `i` on a row, or click it, to
list the partly read files with one line for each failed page, and the
failed and skipped files with their reasons.

### Wiki

lilbee analyzes the documents you've indexed and writes a wiki about them,
inspired by Andrej Karpathy's [LLM Wiki](https://karpathy.ai/llmwiki/). Pages
are per concept or entity rather than per document, so something that shows up
repeatedly in your library gets its own page, written and cited from the source
that mentions it most. Coverage across sources comes from synthesis pages
(`lilbee wiki synthesize`) and the `[[wiki link]]` graph.

A build spends one LLM call per source document, so it is GPU-heavy and its cost
scales with the size of your library, not with how many pages you read. A few dozen
documents takes minutes; a few thousand takes hours. Nothing generates until you ask
for it.

Open it with `/wiki`. Pages live under `$LILBEE_DATA/wiki/`:

| Directory | Contents |
|-----------|----------|
| `concepts/` | One page per LLM-identified concept (e.g. `braking-systems.md`) |
| `entities/` | One page per proper-noun entity extracted by NER (e.g. `henry-ford.md`) |
| `drafts/` | Low-faithfulness or parse-failure pages awaiting your accept/reject |
| `summaries/` | Fallback landing spot for an accepted draft with no published counterpart and no recorded origin type |
| `archive/` | Pages retired by `lilbee wiki prune` |
| `synthesis/` | Cross-source pages produced by `lilbee wiki synthesize` |
| `index.md` | Auto-generated table of contents, grouped by page type |
| `log.md` | Append-only audit trail of every build, synthesize, ingest, lint, and prune, with a per-run line reporting what the quality gates did |

Every section is citation-verified against the source chunks and scored for
embedding faithfulness; low-confidence output routes to `drafts/`. Plain-text
concept slugs inside page bodies are rewritten to Obsidian `[[wiki links]]` so
the graph view shows how ideas connect. The directory is Obsidian-compatible
out of the box.

Turning the wiki on does not generate anything by itself. You wikify
explicitly: run `lilbee wiki build` (`wiki update` is the same full rebuild),
press `b` on the wiki screen in the TUI, pick **Wikify** from the command
palette, or call the build endpoints over HTTP or MCP. In the TUI the run
happens in the background with progress in the Task Center; over HTTP the
build, update, and synthesize routes stream per-phase and per-page progress as
server-sent events.

If you would rather the wiki keep itself current, set `wiki_auto_update` (or
`LILBEE_WIKI_AUTO_UPDATE=1`). Every sync then regenerates the pages its changed
documents touched, without proposing new concepts, so day-to-day re-ingest
never churns existing concept slugs. A sync that touches more than
`LILBEE_WIKI_INGEST_UPDATE_CAP` pages (default 20) skips the regeneration and
tells you to run `lilbee wiki update` yourself, so a bulk import cannot fire
hundreds of LLM calls behind your back.

A build writes every page at once and spends one LLM call per source document,
so its cost tracks how large your library is rather than how much of it you
read. The browse index is the cheap half: `lilbee wiki index` (and every sync)
extracts the names your documents mention with no LLM call at all, so the tree
lists a page as soon as its document lands. `lilbee wiki generate <slug>` then
writes one of those pages for one call, drawing on that subject's chunks across
every source naming it, which is more evidence than a build gives it.

Turning the wiki back off stops new pages being written, but the pages already
generated stay on disk and their rows stay in the index. Remove them with
`lilbee wiki wipe`, the **Delete wiki** command in the TUI palette (or `W` on
the wiki screen while the wiki is still on), `DELETE /api/wiki`, or the
`wiki_wipe` MCP tool. The TUI offers it for you when you switch the setting off. A wipe deletes only what the wiki generated; your documents are untouched.
While the wiki is off, generated pages are excluded from search results even if
you never wipe them.

Lint, drafts review, and prune are available as CLI commands (see
[Wiki commands](#wiki-1)) and as MCP tools.

## Sessions

Conversations save automatically. The first message opens a session and names
it after what you asked; each turn is appended as it lands. There is no save
step.

- **The drawer** (`ctrl+o` or `/sessions`) docks the session list beside the
  live chat. Type to filter, `enter` resumes, `^n` new chat, `^r` rename,
  `^d` delete.
- **The Sessions tab** is the same list full-screen.
- **The CLI**: `lilbee sessions list / show / fork / export / rename / delete` (see
  [Sessions commands](#sessions-1)).

Resuming restores the transcript and switches back to the model the
conversation used, if it is still installed; otherwise lilbee keeps the
current model and says so.

Forking keeps a conversation and branches from it, like a save state. A fork
is a new session with a copy of the first messages of another one; the
original never changes. In the chat, `/fork` opens a picker with one row for
each answer, newest first. Each row shows the first line of the answer and the
question it answers. Choose a row to fork after that answer: the fork keeps
every message up to and including the answer, and the input is empty for your
next question. If no answer exists yet, `/fork` tells you that nothing can be
forked.
The fork is titled "<title> (fork N)" and sits at the top of the list.

Exporting writes a conversation as a markdown document: YAML front matter
(title, session id, model, created and updated times, and the source session
for a fork), then one `## User` or `## Assistant` section per turn with each
answer's numbered sources. In the chat, `/export-chat` writes it to the current
directory; `lilbee sessions export` prints it or writes it with `-o`. Files are
owner-only (`0600`) on macOS and Linux, and an explicit path replaces an
existing file. Sources appear as plain names with their page or line range,
such as `manual.pdf, page 3`, with no links. A markdown heading inside a
message moves down two levels (to `###` or below), so it stays inside its turn.

Sessions are append-only JSONL files under `<data_dir>/sessions/`, one per
conversation. No database; back them up or sync them like any other file.
The same surface exists over HTTP (list, read, export, create, append, fork,
rename, delete), so a script can own a conversation the way the TUI does. The TUI,
HTTP server, and CLI are one conversation space: start a chat in Obsidian,
continue it in the terminal.

A turn carries its Sources list in `source_refs`. Each entry has a `source`,
a `label` (the name a client shows), a `citation_number` (the `[n]` the answer
cites it by, or null) and a `locator` (`page N`, `pages A-B`, `line N`,
`lines A-B`, or empty). A client that appends a turn sends `source`,
`citation_number` and `locator`, and lilbee adds the `label` on the way
back. A turn saved with `source_refs` never holds the list in `content`. The older `sources`
field, a plain list of names, stays for older clients. If a client sends both
fields, `sources` is dropped and lilbee derives it from `source_refs`. If a client
sends only `sources`, lilbee stores them as `source_refs` with no citation numbers.
A turn saved before `source_refs` existed returns its content as saved, its
`sources`, and an empty `source_refs`.

Agents get the same tools over MCP, but they are off by default: most agent
hosts already track their own history, and the tools cost context on every
request. Turn on `mcp_sessions_enabled` if you want agents keeping saved
conversations. All MCP agents share these sessions. They stay separate from yours: they never
appear in your session list, and agents cannot list or read yours. The one
bridge is explicit: an agent can take over a session whose id you hand it
(`claim=true`, which moves it to the agent's space), and
`POST /api/sessions/{id}/claim` brings one back.

To keep nothing, turn `sessions_enabled` off in Settings: nothing is written
to disk, `ctrl+o` leaves the footer, and the Sessions view says sessions are
off instead of showing an empty list. That covers the TUI, HTTP server, and
CLI; `mcp_sessions_enabled` governs the agent half independently.

### When a conversation outgrows the model

By default, turns that no longer fit the model's context window stop being
sent. They stay on screen; a `context` gauge by the prompt shows the window
filling, and a rule in the transcript marks where the model's view now
begins. The gauge and the trigger below use the chat model's own token count.
When no local engine can count (a remote model, or no engine running), they
use an estimate, and the gauge shows it as `~62%`.

To keep the old context instead, turn on `chat_compaction` in Settings. When
the window fills, lilbee folds the oldest turns into short notes the model
keeps reading. The fold is a model call (the gauge shows `condensing…` while
it runs), around a second or two with a small model, even on CPU. Either way
the transcript on screen and on disk is never touched; only what the model
is sent changes.

## The engine lifecycle

lilbee loads the model lazily, the way Ollama and LM Studio do: the TUI never
waits for the engine, a real llama.cpp server that starts loading in the
background the moment the app opens. Ask something before it's ready and the
answer bubble carries the load until your answer streams. Nothing freezes and
nothing is silently queued.

One engine serves every lilbee process on the machine with the same model setup:
open a second TUI, point a coding agent at `lilbee mcp`, or run `lilbee serve`
alongside, and they all bind to the same loaded models instead of building their
own. A process with another setup builds a private engine beside the shared one.
A process reads its load settings once, when it starts. If another process writes
a load setting such as `num_ctx`, the engine restarts with the new value. A process
that still holds the old value then builds a private engine; restart that process
to bind again. The engine stops
when the last lilbee process exits, so the machine is left clean by default; no
VRAM, RAM, or stray processes are held while nothing is running. Two knobs
adjust that:

- **Keep engine warm** keeps the weights loaded while any lilbee process runs,
  so a relaunch or a second client skips the load. After every lilbee process
  has exited, the weights unload after the idle time and a small proxy process
  stays behind. Recommended if you relaunch often or use lilbee mainly through
  coding agents, whose sessions come and go.
- **Engine idle ttl minutes** sets that idle time, five minutes by default (the
  same idea as Ollama's keep_alive). With keep engine warm off, it bounds how
  long idle weights stay in memory while lilbee runs. With keep engine warm on,
  it counts from the exit of the last lilbee process. The memory frees itself;
  the proxy process is a few tens of MB and no VRAM. `0` keeps weights loaded
  until the engine stops.
- A change to either setting applies at the next engine start. Run
  `lilbee engine stop` to apply it now.
- **`lilbee engine stop`** frees the shared engine immediately from any
  terminal, no TUI needed, whichever process started it. It reaches the machine
  slot and this project root's own overflow engine; a private overflow engine
  built for a different project root is stopped by running the command from
  that root.

Both knobs live in the TUI Settings screen, MCP `lilbee_settings_set`, the HTTP
config API, and `config.toml`. Changing a model takes effect on your next
prompt, from whichever surface you changed it. If no one else is using the
engine it restarts on the new configuration; if other lilbee processes are
serving from it, theirs keeps running and yours either rebinds, when the
running engine already serves what you asked for, or starts its own alongside
it. The first launch after a reboot is always a cold one.

To stop the engine without opening the TUI:

```bash
lilbee engine stop
```

It reports whether anything was running, frees the GPU immediately, and is safe
to run at any time.

A stop signal, such as `kill` or the hangup of a closed terminal, makes each
lilbee command stop the engine and exit within 30 seconds, and `lilbee serve`
within 60 seconds. If `lilbee sync`, `lilbee add`, `lilbee rebuild` or
`lilbee remove` is writing to your library at that moment, that write ends first,
however long it takes. The signal can cut a write of another command.
`lilbee serve`, and the MCP server after the program that started it ends, wait
60 more seconds for a write and then cut it. On Linux and macOS the TUI also
exits when its terminal is gone and no signal arrives. A second signal ends lilbee
at once, or within 2 seconds if nothing reads its error output, and it can cut a
write. Repeated hangups count as one.
If an engine needs longer to stop, lilbee exits first and the engine ends about a
second later. If the exit cuts a sync, the next sync does the rest.

A TUI that you start with the hangup signal ignored keeps running when its
terminal closes. `nohup` ignores that signal, but it also redirects the output,
and the TUI does not start without a terminal for its output. A TUI in tmux or
screen keeps running when you detach or close the outer terminal.

### Choose the engine

Each model runs on the engine that loads its format. By default, `auto` chooses
the engine for each role from the format of the model and the hardware. Use these
commands to see or change the choice:

```bash
lilbee engine roles
lilbee engine use chat <model> <engine>
lilbee engine prefer <engine>
lilbee engine list
lilbee engine install <engine>
```

The [engine guide](engines/README.md) has the details:

- [The engines](engines/README.md): what each engine is, the hardware it serves,
  and which engines `auto` chooses.
- [How auto chooses an engine](engines/auto.md): the choice for each role and each
  kind of hardware.
- [Choose the engine of a model](engines/choose.md): the CLI, the TUI, REST and MCP.
- [Install, list and remove engine builds](engines/install.md): packs, local
  installs, and the engines you install yourself.

### When your llama-server is older than lilbee expects

lilbee is built against one llama.cpp build. An older `llama-server` can fail to load a model that
the pinned build loads. If the one that runs is older, `lilbee engine list`, `/engine list`, the
Engines tab in Settings, and the error of a failed model load name the file, its build, the pinned
build and the fix. `GET /api/health` also reports the `engine_outdated` warning, except for a file
that you chose with `LILBEE_LLAMA_SERVER_PATH`, and when none of your models runs on `llama-server`.

`lilbee --json engine list` carries the same facts under `server_build`: `source`, `file`, `build`,
`pinned_build`, `state` (`older`, `current`, `newer` or `unknown`) and `remedy`. A build that lilbee
cannot read is `unknown`, and lilbee says nothing about it.

## Memory

lilbee can remember durable facts about you and standing preferences for how
you want answers, and recall them into context on later turns regardless of
which conversation they came from. Memory is **off by default**, so users who
don't want it pay nothing and never expose the injection surface. Turn it on
once:

```
/set memory_enabled true
```

Then save things to remember. A leading `pref:` stores a standing preference
(always recalled); anything else is stored as a fact (recalled by relevance):

```
/remember pref: keep answers terse, show code first
/remember the Crown Vic manual is my main brake-work reference
```

Next time you ask a question, the relevant preference and facts are folded
into the system prompt before the model answers. A recalled fact can also show
in the sources of an answer, under a `memory:` name beside your documents. A
preference never shows there. Open `/memories` to list, delete, or share entries.
The list holds every memory your answers use, so it also holds the ones an agent
stored as shared, with the name of that agent. You can delete those too, and then
the agent loses them. You cannot change whether the memory of an agent is shared.

Memory lives in the active library's data directory, so it follows
[per-project libraries](#per-project-libraries) automatically. A factory
`/reset` clears it; a `/rebuild` (which only re-indexes documents) leaves it
alone. If you switch embedding models, your memories are re-embedded from their
stored text during the rebuild, so recall keeps working.

**Sharing model.** Your own memories are private to you unless you mark them
shared. Agent memories are private to that agent by default, except between the
agents that [share memories](#agent-memory). A private agent memory never goes into
your prompt. One that the agent stores as shared does.
The [HTTP API](#http-server) cannot tell a program from you. An answer from
`/api/ask` or `/api/chat` uses your memories, and `/api/memories` lists them, for
each program that has [your key](#http-server). That list also holds the memories
that agents stored as shared, and such a program can delete them. An agent that
`lilbee launch` starts has the key for agents, which does not open these routes.

**Auto-extraction (optional, off by default).** With `memory_auto_extract`
on, the TUI runs a small background pass after each answer that saves durable
facts and preferences from the exchange, so memory builds up as you chat. The
saved memories are recalled like any others; review and prune them anytime in
`/memories`.

```
/set memory_auto_extract true
```

The `lilbee memory` CLI group (`add` / `list` / `recall` / `remove`) and the
REST `/api/memories` routes operate on the same memories from outside the TUI.

| Setting | Default | Meaning |
|---------|---------|---------|
| `memory_enabled` | `false` | Master switch for the whole subsystem |
| `memory_auto_extract` | `false` | Background extraction after each TUI turn |
| `memory_top_k` | `5` | Max facts recalled per turn |
| `memory_max_distance` | `0.6` | Recall cutoff (lower is stricter) |
| `memory_token_budget` | `512` | Token cap on the injected memory block |
| `memory_max_per_owner` | `200` | Soft cap before oldest memories are evicted |

## Agent integration

lilbee is also the retrieval backend for AI coding agents. Wire it into any
agent that speaks MCP (Claude Code, opencode, Cursor, anything else) and the
agent calls `lilbee_search` / `lilbee_add` and gets back cited snippets it can
quote back. `lilbee_ask` returns a finished answer with its cited sources in one call. Your files, the embeddings, and the index stay on your computer.
See the [`lilbee-mcp` skill](../plugins/lilbee/skills/lilbee-mcp/SKILL.md) for the search
and citation workflow. It teaches an agent to use the MCP tools when connected and the
[JSON CLI fallback](#json-cli-fallback) below when not.

### Install in your agent

First, [install lilbee](../README.md#install) itself. Use Homebrew, `npm install -g lilbee`, `pip`, or `uv`. A plugin does not install lilbee. Every route starts the MCP server with `lilbee mcp`, so `lilbee` must be on your PATH.

Then run the one command for your agent:

| Agent | Install |
| --- | --- |
| Claude Code | `claude plugin marketplace add tobocop2/lilbee`, then `claude plugin install lilbee@lilbee`. Adds the skills, the worker agent, and the MCP server. |
| opencode | `opencode plugin lilbee --global` on opencode 1.x, `opencode plugin add lilbee` on opencode 2.x. Adds the skills and the MCP server. |
| pi | `pi install npm:lilbee`. Adds the skills and the MCP server. |
| Hermes | `npx skills add tobocop2/lilbee -g -a hermes-agent` for the skills only. Then add the MCP server to `~/.hermes/config.yaml` (below). |
| Any other agent | `npx skills add tobocop2/lilbee -g` for the skills only. Register the MCP server with the command `lilbee mcp`. |

A plugin (Claude Code, opencode, pi) adds the MCP server and both skills. `npx skills add` adds only the skills, so you must set up the MCP server yourself, as shown below. If you installed with npm, run `lilbee prepare` so the first agent start does not wait on the download. The `npx skills` commands need Node 22.20 or later. The `-g` flag installs the skills globally, so the agent reads them in every project; without `-a`, the skills go to every agent the installer detects. These installs add lilbee to the agent you already run; `lilbee launch` stays the route for running the agent on local models.

Hermes can load a plugin that bundles an MCP server, but lilbee does not ship one for Hermes yet. Hermes takes this entry in `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  lilbee:
    command: lilbee
    args: [mcp]
```

Any MCP config takes the same two fields. If you did not install lilbee, use `npx` or `uvx` instead:

```
command: lilbee   args: [mcp]
command: npx      args: [-y, lilbee, mcp]
command: uvx      args: [--from, "lilbee>=0.6.90b0", lilbee, mcp]
```

The first `npx` start downloads the lilbee binary, and the first `uvx` start installs lilbee's Python packages. Either can take long enough for an agent to time out, so run the command once in a terminal first. The `--from` version lets `uvx` pick a lilbee pre-release without pulling pre-releases of other packages.

### Client config blocks

`lilbee agent-config <client>` prints a paste-ready config for one client,
filled in with the running server's address and its key for agents:

```bash
lilbee agent-config claude     # Claude Code mcpServers block
lilbee agent-config opencode   # opencode.json provider + MCP server
lilbee agent-config hermes     # hermes config.yaml fragment
lilbee agent-config litellm    # LiteLLM proxy config.yaml snippet
```

opencode and hermes get lilbee as a model provider and as an MCP server.
`lilbee launch pi` writes nothing into pi's config. It starts pi with lilbee's pi extension and the `lilbee-mcp` skill for that session only, and the extension registers lilbee as the provider and the MCP server from the launch environment. The launcher is tested with pi 1.5.0, and pi needs Node 22.19 or newer.
Claude Code brings its own model, so it gets the MCP tools only. The claude
block registers the running server over HTTP; the alternative block printed on
stderr has Claude Code start `lilbee mcp` itself instead.

The same blocks come off the running server over HTTP, which is what a GUI
client should use. `GET /api/agent-config` lists the supported clients and
whether each one's CLI is installed on this machine:

```json
{
  "clients": [
    { "client": "claude", "cli_detected": true, "cli_path": "/opt/homebrew/bin/claude" },
    { "client": "hermes", "cli_detected": false, "cli_path": null },
    { "client": "opencode", "cli_detected": true, "cli_path": "/usr/local/bin/opencode" }
  ]
}
```

`GET /api/agent-config/<client>` returns that client's document. JSON clients
get it in `config`, hermes gets its rendered YAML in `content`, and claude also
carries the subprocess form in `stdio_config`. Both routes need
[your key](#http-server), and the document carries the key for agents. Fetch the
document when you need it rather than saving it: both keys are made fresh on every
server start, so a copy written to disk stops working after a restart.

```bash
curl -H "Authorization: Bearer $(jq -r .token <data-dir>/server.json)" \
  http://127.0.0.1:8080/api/agent-config/claude
```

### Serving a large agent fleet

One daemon serves many agents at once, and two limits bite before the GPU does.
Synchronous work is run off the event loop in a thread pool sized by
`mcp_tool_threads` (40 by default, which is what the async runtime uses when
nothing says otherwise); past that, retrieval calls queue while the disk and CPU
sit idle, so raise it when a lot of agents search at the same time. Each
connected agent also holds a socket, and macOS still defaults to 256 open files
(most Linux distributions to 1024), which shows up as connection failures rather
than slowness. Raise it in the shell you start the server from:

```bash
ulimit -n 4096
lilbee serve
```

The server logs the current limit at startup when it is low enough to matter.

### Agent memory

Agents get their own [memory](#memory) through the `lilbee_memory_remember` and
`lilbee_memory_recall` MCP tools (memory must be enabled first, e.g. the agent
calls `lilbee_settings_set({"memory_enabled": true})`). An agent's memories are
scoped to the name of that agent and private by default: an agent with another
name won't see them (the exceptions are below), and they don't go into your
prompt. A memory that an agent stores with `shared=true` does go into your
prompt, and other agents still don't see it over MCP. Over MCP an agent lists
and removes only its own. A program with [your key](#http-server), but not an
agent that `lilbee launch` starts, can list and remove what you can. An agent
can recall its own facts plus any facts of yours you've marked shared. Recall
returns no preferences. `lilbee_memory_list` shows the agent's own preferences.
`lilbee_ask` answers with the
agent's own facts and preferences and with yours that you've marked shared, and a memory that `memory_auto_extract` saves from that answer
belongs to the agent.

Each agent's memories are namespaced by an owner like `agent:opencode`.
lilbee derives the agent id from the MCP client name when it can, but pin it
explicitly so it stays stable across sessions and clients. A name
with signs, accents or letters of another alphabet also gets a short code at its
end, so "Café" and "caf" have different owners. Upper and lower case count in
such a name, so "Café" and "CAFÉ" have different owners too. An extra, leading or
trailing space, dot, hyphen or underscore also keeps names apart.

These agents share memories:

- Agents whose names are words of English letters and digits, and differ only in
  upper and lower case, or in the space, dot, hyphen or underscore between two
  words.
- Agents that give no name. They have one owner, so each can read and delete the
  memories of the others, and `memory_max_per_owner` counts them together.
- Agents that shared an owner in an earlier version. They still share the memories
  from that time. When one of them updates such a memory, lilbee stores the new
  one and keeps the old one too. To delete the old one, use
  `lilbee_memory_forget`. The old memories can also count toward the
  `memory_max_per_owner` of one of these agents. Above that limit, lilbee deletes
  the oldest memories.

To give an agent an owner of its own, set `LILBEE_AGENT_ID` in its MCP server
config:

```json
{
  "mcpServers": {
    "lilbee": {
      "command": "lilbee",
      "args": ["mcp"],
      "env": { "LILBEE_AGENT_ID": "opencode" }
    }
  }
}
```

```
lilbee_memory_remember({"text": "retrieval knobs live in core/config/model.py", "kind": "fact"})
# -> stored under owner agent:opencode
lilbee_memory_recall({"query": "where are retrieval settings"})
# -> returns that note next session; lilbee_search results never mix in memory
```

### Editor chat over the Agent Client Protocol

`lilbee acp` runs lilbee as an agent for editors that speak the Agent Client Protocol. The editor starts the command and talks to it over stdin and stdout. Each prompt is one chat turn: the answer streams back as it is written, and each cited source arrives as a link to its file.

The agent reads text prompts only. It refuses an attachment with an error that names the block. A session is saved when `sessions_enabled` is on, so the editor can load it again, and the TUI and the REST API can continue it. The command refuses `--json`, because stdout carries the protocol.

### JSON CLI fallback

Every lilbee CLI command accepts `--json` (or `-j`) before the subcommand for
structured output. Use this as the shell-out path for agents that can't speak
MCP. The shape mirrors the MCP tools: one JSON object per stdout line, errors
return non-zero exit with `{"error": "..."}`, and `distance` scores are
lower-is-more-relevant. Vectors are stripped from output.

**Read (inline):**

```bash
lilbee --json status                           # indexed sources, models, totals
lilbee --json search "query" --top-k 12        # cited chunks (may ask the chat model for query variants)
lilbee --json chunks manual.pdf                # inspect how one source was chunked
lilbee --json topics "auth"                    # concept-graph view of a query
lilbee --json model list                       # installed models
lilbee --json model show <ref>                 # facts of a model, installed or not
lilbee --json model show <ref> --description-part 1  # and its publisher's description
lilbee --json version
lilbee --json self-check                       # runtime + model self-check
```

**Write (LLM calls or long ops):**

```bash
lilbee --json add ~/docs ~/notes               # register files / dirs, index them in place
lilbee --json add https://example.com/page     # URL becomes a markdown source
lilbee --json sync                             # re-index after edits to the documents directory
lilbee --json rebuild                          # drop the index and re-ingest every document
lilbee --json remove manual.pdf                # drop chunks (source files are always kept)
lilbee --json remove reports/2024              # a folder: remove everything indexed beneath it
lilbee --json remove '**/*.log'                # a glob: remove every matching source
lilbee --json ask "question"                   # full local RAG (local llama-server fleet or remote backend)
lilbee --json model pull <ref>                 # download a model, streams JSON progress events
lilbee --json model pull <ref> --allow-unsupported  # override the architecture-compat check
lilbee --json model rm <ref>                   # delete an installed model
lilbee --json model use chat <ref>             # set the chat model (also rerank, vision)
lilbee --json reset --yes                      # factory reset (destructive, requires --yes)
lilbee --json init [path]                      # create a .lilbee/ in a directory
```

For `model rm`, `<ref>` can be the repository name alone when one model of that
repository is installed. With several, the command removes none and names them.
Add `#gguf` to the name to count the GGUF models only.

`model rm` deletes the files that lilbee downloaded for the model, even when
another program uses them from the same model cache. It keeps a file with no download
record, or that changed since the download, and prints its full path (`kept_files` in
JSON output). Delete a kept file if no other program uses it.

Version 0.6.90 kept no download record. If its model is in the default models folder of
lilbee, `model rm` deletes what version 0.6.90 deleted. On Linux and macOS a second copy
can stay in the shared `blobs` folder of the models folder, and the command prints its
path. If the models folder is another one, or a link to another place, the command deletes
only the copy that lilbee made and prints where the other files are.

`add` is the most common entry point: files, directories, and URLs all go
through it, and indexing happens in the same call. Long ops take seconds to
minutes; the final JSON includes per-file outcomes and counts.

**Wiki (opt-in):**

```bash
lilbee --json wiki status                      # page counts + wiki_enabled flag
lilbee --json wiki build                       # generate the topic / entity wiki
lilbee --json wiki update                      # refresh after a sync (full rebuild today)
lilbee --json wiki synthesize                  # cross-source synthesis pages
lilbee --json wiki lint                        # orphans, stale citations, pending drafts
lilbee --json wiki citations <page>            # citations a page makes
lilbee --json wiki citations --source <doc>    # pages citing a source document
lilbee --json wiki drafts list                 # pending drafts with drift + faithfulness
lilbee --json wiki drafts diff <slug>          # unified diff between a draft and the live page
lilbee --json wiki drafts accept <slug>        # publish a draft (concepts/, entities/, synthesis/, or summaries/)
lilbee --json wiki drafts reject <slug>        # discard a draft
lilbee --json wiki index                       # rebuild the browse index (no LLM call)
lilbee --json wiki generate <slug>             # write one indexed page (one LLM call)
lilbee --json wiki prune                       # archive stale pages
lilbee --json wiki wipe --yes                  # delete every generated page and its rows
```

**Two patterns worth knowing:**

- **`search` vs `ask`.** `search` returns raw chunks and generates no answer. By default it
  may ask the chat model for query variants. Use it
  when your agent has its own LLM and just needs context from your files. `ask` runs
  lilbee's local RAG end-to-end and returns an answer with sources. Most
  non-MCP agents want `search`.
- **Read `warnings`.** When a search step fails (hyde blend, query
  expansion, concept boost, concept expansion or reranking), the search still
  returns the rows it has, and `warnings` names each failed step with a `code`, a
  `message` and a `remedy`. The rows can miss matches, or stay in retrieval
  order when reranking failed. A `rerank_failed` `message` names the kind of
  failure in fixed text (the server log holds the full error). The text CLI prints
  the same warnings on stderr. `GET /api/search` keeps its array body and
  sends the list in the `X-Lilbee-Warnings` response header, only when it is
  not empty. `/api/ask` and `/api/chat` carry `warnings` in the body, the
  streams send a `search_degraded` event before the first token, and the MCP
  `search` tool returns `warnings` in its structured result. The first search
  after the engine pack installs on a computer with a GPU the pack cannot use
  carries one more warning, with the code `gpu_not_served`, once. The same code
  appears in the engine health warnings when a model runs on the CPU although its
  engine build and this computer have a GPU for it.
- **Self-check tests the answer.** `lilbee self-check` loads the configured chat
  and embedding model, each on its own engine. With no configured model it
  loads an installed GGUF, or downloads a small one. The chat model must name
  the capital of France in its reply. The embedding model must return a vector
  of finite values that are not all zero. A chat model that is quantized so far
  that it cannot answer fails the check.
- **Self-check exit codes.** The check exits 0 only when each model you asked
  for was tested: chat, and embedding unless you pass `--skip-embedding`. It
  exits 1 when a test fails, when a configured model is not installed, or when
  no installed engine runs it. The message gives the reason and the command that
  repairs it, and `--json` lists the role under `skipped`. The check covers
  local models only. If the configured model runs on a remote service, the check
  says so, tests a local model instead, and exits with the result of that test.
- **Self-check names the device.** `lilbee self-check` prints where each model
  runs: on the GPU with its layer count, partly on the GPU, on the CPU, or not
  known. It says GPU only when the engine reports it. The check fails when the
  engine build and the computer have a GPU and the model runs on the CPU. It
  passes when the CPU is asked for (`n_gpu_layers = 0`, or a CPU placement), the
  build is for the CPU, or the computer has no GPU that the build can use.
  `--json` carries a `devices` object
  with one entry for each model: `device` (`gpu`, `partial`, `cpu` or
  `unknown`), `labels`, `layers` and `cpu_cause`.
- **A failed notes save keeps the answer.** When a chat turn folds older turns
  into notes and the session cannot save them (for example, on a full disk),
  the client still gets the answer. `/api/chat` adds a warning with the code
  `notes_not_saved` to `warnings`. `/api/chat/stream` sends an `error` event
  with the same `code` as the last event of the stream, after `done` and after
  any `memory_extracted` event. The server log holds the full error.
- **A refused embedding role answers 400.** If the saved placement refuses the
  embedding role, `GET /api/search` answers 400 with the reason in the
  body. Earlier versions answered 503. Other search failures still answer 503.
- **Citation rule still applies.** Every fact stated from `search` results must
  trace back to a chunk's `source` + line range, exactly as returned. Don't
  invent.

**Output shape:**

```json
// lilbee --json search "oil change interval" --top-k 3
{"command": "search", "query": "oil change interval", "results": [
  {"source": "manual.pdf", "label": "manual.pdf", "chunk": "Change oil every 5,000 miles...", "distance": 0.23, "chunk_type": "raw"}
], "warnings": []}

// lilbee --json ask "oil change interval?"  (each source also carries the [n] the answer cites it by)
{"command": "ask", "question": "oil change interval?", "answer": "Every 5,000 miles [1].", "sources": [
  {"source": "manual.pdf", "label": "manual.pdf", "citation_number": 1, "chunk": "Change oil every 5,000 miles...", "chunk_type": "raw"}
], "cited_sources": [...], "dropped_sources": [...], "retrieval_query": null, "warnings": []}

// lilbee --json status  (sources: the newest 10; document_count: the real count)
{"command": "status", "config": {...}, "sources": [{"filename": "manual.pdf", "file_hash": "3f9a1c0b7d2e", "chunk_count": 42, "ingested_at": "2026-10-16T09:30:12"}], "source_kinds": {"document": 1}, "document_count": 1, "total_chunks": 42, "index": {"embedding_model": "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf", "embedding_dim": 768}, "skipped": [], "skipped_total": 0, "partly_read": [], "partial_total": 0, "ocr_note": "..."}

// lilbee --json status --list-sources  (every document, one object per line)
{"filename": "manual.pdf", "file_hash": "3f9a1c0b7d2e...", "chunk_count": 42, "ingested_at": "2026-10-16T09:30:12.481000+00:00"}

// lilbee --json sync  (OCR failed on one page of a scanned PDF, one file failed)
{"command": "sync", "added": ["scan.pdf"], "updated": [], "failed": ["locked.pdf"], "skipped": [], "partial": [{"name": "scan.pdf", "pages": [{"page": 3, "error": "...", "recovered": false}]}], "reasons": {"locked.pdf": "..."}, ...}

// lilbee --json model pull <ref>  (streams events, then a final "done" line)
// "format" is the weight format, "engine" the engine that runs it (null when none does);
// for a pull from a remote server, progress events omit both and the done line sets both to null
{"event": "progress", "model": "...", "bytes": 12345678, "total": 999999999, "format": "gguf", "engine": "llama.cpp"}
{"event": "done", "model": "...", "installed": true, "format": "gguf", "engine": "llama.cpp"}
// "role_set" is a string only when the pull filled a model setting, such as "embedding_model"
// "warning" is a string only when the pull has something to tell you
{"event": "done", "model": "...", "installed": true, "warning": "... is named as a vision model, but its repo lists no projector file."}
```

**Gaps vs MCP.** The CLI doesn't expose `crawl` (non-blocking URL crawling) or
per-key settings management. Use `add <url>` for one-shot URL ingest. For
continuous crawling or programmatic settings, the HTTP server exposes both: see
the [REST API reference](https://lilbee.sh/api/).

> [!CAUTION]
> **Private data and cloud agents**
>
> When an agent queries lilbee, retrieved chunks are sent to whatever LLM the
> agent uses, including cloud-hosted models. If your index contains private,
> confidential, or sensitive documents, verify two things before connecting an
> agent:
>
> 1. **Check which database is active.** Run `lilbee status` and confirm the
>    data directory is the one you intend the agent to access. lilbee walks up
>    the directory tree to find `.lilbee/`, so you may be exposing a different
>    project's data than you expect.
> 2. **Know where your agent sends data.** If the agent uses a cloud-hosted
>    model, your document chunks will leave your machine. Use a local model
>    (native GGUF on the managed llama-server fleet, or a local
>    OpenAI-compatible server) if your documents must stay private.

## Per-project libraries

lilbee uses a git-like per-project model. Running `lilbee init` from a project
directory creates a `.lilbee/` folder there, just like `git init` creates
`.git/`. Once initialized, every lilbee invocation from that directory (or any
subdirectory) automatically uses the local database, both in the TUI and from
the CLI:

```bash
cd ~/projects/my-engine
lilbee init                  # creates .lilbee/ here
lilbee                       # launches the TUI scoped to this library
```

If there's no `.lilbee/` in the current directory, lilbee walks up the tree
looking for one; if none is found, it falls back to the global database at the
platform default location (see [Data locations](#data-locations)). `/status`
in the TUI (or `lilbee status` from the shell) shows which database is active.

## Keeping files out of the index

### What lilbee already excludes

Before you write a pattern, check what sync already excludes on its own:

- Formats it cannot read. lilbee indexes the file types it can extract,
  plus source code, and nothing else.
- Every dot-file and dot-directory, including `.git/`.
- A built-in directory list: `node_modules`, `__pycache__`, `venv`,
  `build`, `dist`, `target`, `vendor`, `_build`, `coverage`, `htmlcov`,
  and any name ending in `.egg-info`.

`LILBEE_IGNORE_DIRS` adds more directory names, comma-separated. It only
adds names. There is no way to take a built-in name off the list.

lilbee never indexes its own files: the data folder, the engine folders, the `logs`
and `shards` folders, `config.toml`, `state.toml` and `sync.turn.owner.json`. If you
add one of them, or a link to one, lilbee refuses it. If you add a folder that holds a
library, lilbee leaves these files out. This also applies to the other lilbee
libraries on your computer. The next sync removes files of these that an earlier
version indexed.

```bash
LILBEE_IGNORE_DIRS=generated,fixtures lilbee sync
```

### .lilbeeignore

For what that list misses, write a `.lilbeeignore`. The syntax is
`.gitignore`'s: `*` and `**` globs, a trailing `/` to match directories
only, and a leading `!` to add something back.

Use it when the problem is a supported file type rather than a directory
name: vendored JavaScript, test fixtures, generated Markdown, a
checked-in copy of `site-packages`.

lilbee never reads a repo's `.gitignore`. Repos commit binaries and
vendor trees, and a repo that excludes `docs/` from git holds the content
you most want indexed.

### Where to put it

**One file covers everything you index.** It sits in your data directory,
so in a `lilbee init` project it is `.lilbee/.lilbeeignore`, and
otherwise it is the global data directory. `lilbee init` writes a
commented copy for you.

**A `.lilbeeignore` inside a tree covers that directory and everything
below it.** Put one at the top of a repo to scope patterns to that repo,
or deeper to narrow them further.

The deeper file wins, so it can add back what the wider one excludes:

```
# .lilbee/.lilbeeignore -- everything you index
*.min.js
*.parquet

# ~/code/myrepo/.lilbeeignore -- this repo only
testdata/
!jquery.min.js
```

sync never indexes the ignore files themselves.

### sync does not walk an excluded directory

The `!` above works because `*.min.js` matches files. An excluded
*directory* behaves differently: sync never walks into it, so no pattern
below it can add a file back. `!testdata/keep.md` under `testdata/` does
nothing. This is git's rule.

To keep one file out of a tree you otherwise index, exclude the files
rather than the directory.

### Changing patterns later

The patterns govern what sync takes in. A pattern you add today stops
those files being indexed from now on; it does not touch what an earlier
sync already indexed. This matches `.gitignore`, which does not untrack
a file you have already committed.

To drop what a new pattern excludes, ask for it:

```bash
lilbee sync --prune-ignored
```

That removes the matching documents from the index and reports them as
`Removed`. Source files are never touched. The same option is on every
surface: `/prune-ignored` in the TUI, `{"prune_ignored": true}` to
`/api/sync`, and `prune_ignored=true` on `lilbee_sync`.

Nothing is written to hold a pruned file out. Delete the pattern and the
next sync indexes it again, so a prune you regret costs a re-index, not
the document.

lilbee always indexes a file you name yourself. `lilbee add
~/notes/report.pdf` beats a pattern that would exclude it, because
naming a file is the stronger instruction.

## Cloud models

lilbee runs entirely on your machine until you set a cloud provider's API
key. There are two ways to use cloud models when you want to:

- **Bring your own key, inside lilbee.** Install the `[providers]` extra and add
  an API key in `/settings` → API-Keys, then pick a cloud model from the model
  bar picker or the Frontier tab in `/catalog`. The TUI shows a persistent
  warning whenever a cloud role is active.
- **Pair lilbee with a cloud agent over MCP.** lilbee stays the local part:
  your files, the embeddings, the search index. The agent (Claude Code,
  opencode, anything that speaks MCP) calls `lilbee_search` / `lilbee_add` / `lilbee_ask` and
  gets back cited snippets or an answer. See [Agent integration](#agent-integration).

Either way your files and the index never leave the machine; only the queries
and the snippets the model needs to answer cross the wire when you opt in.

To use a server that you run yourself, add a server preset. See
[Server presets](presets.md).

---

## Reference for advanced users

Everything from here on is for users who want to script lilbee, run it
headless, integrate it with an agent over MCP, or override individual settings
without opening the TUI. None of it is required for everyday use; the TUI
exposes all of these through pickers, `/settings`, and slash commands.

## CLI commands

Every TUI action is also a CLI command. Indexing and search need an embedding
model installed first (the default Nomic v1.5 GGUF is fine):

```bash
lilbee model pull nomic-ai/nomic-embed-text-v1.5-GGUF   # sets the embedding model when none is set
lilbee model browse                                     # pick a chat model interactively
```

When a model download stalls, `lilbee model pull` prints each failed attempt on
its own line. The first-run pull and the TUI task show it in the progress line.
With `HF_HUB_VERBOSITY=error`, the notices for the hub's in-place resumes are
hidden; the notices for a repeated transfer and a restarted download still show.

Without an embedding model installed, every `lilbee add` call reports the file
as `failed` with `Model '…' not found in registry`.

### Index and search

```bash
lilbee add ~/Documents/manual.pdf       # add a file
lilbee add ~/notes/                     # add a directory
lilbee add ~/docs/*.md ~/data/report.pdf
lilbee add manual.pdf --force           # re-index in place (default is skip-if-present)

lilbee search "oil change interval"
lilbee search "oil change interval" --top-k 20

lilbee ask "What is the recommended oil change interval?"
lilbee ask "Explain this" --model qwen3
```

`search` only needs the embedding model; `ask` also needs a chat model.

Press Ctrl+C to stop `lilbee add`, `lilbee sync`, `lilbee rebuild`, or the sync
that runs before `lilbee ask`. The command exits with status 130. A stopped
`add` names the files it did not add, and `lilbee --json add` lists them in
`not_added`.

Over HTTP, give `POST /api/add` an `add_id` in its body, or `POST /api/add/upload`
an `add_id` query parameter. The id has 1 to 64 letters, digits, `_` or `-`. To
cancel that add, send `POST /api/add/cancel` with `{"add_id": "..."}`. The route
answers `200` with `{"add_id": "...", "cancelling": true}`, or `404` when no add
runs with that id. An add that already runs with the same id answers `409`. The
cancel removes what the add did not finish, as Ctrl+C does: a source with no
file indexed is no longer added, and its files on disk stay as they are. An
uploaded file that the upload created and the server did not index is deleted.
The add stream ends with a `done` event that carries `"cancelled": true` and
`not_added`. A client that only closes the stream stops the sync and keeps every
source.

If you add a folder that contains a source you already added, the folder takes
that source in. `lilbee add ~/notes` after `lilbee add ~/notes/work` prints
`Registered 1 source(s); notes now includes work`. The documents of `work` keep
their index entries and get the names `notes/work/...`, so nothing is read or
embedded again, and the sync that follows indexes the other files in `notes`.
A file you removed from `work` stays removed. `lilbee --json add` lists the
sources a folder took in under `absorbed`, and so do `/api/add` and
`lilbee_add`. `Lilbee.add` in the Python library takes the source in too, but
it returns the result of the sync only and names no source. A script that
names a document by its old name, such as
`lilbee remove work/plan.md`, must use `notes/work/plan.md` from then on.

The index stores where each document is, and a name is the label of the
deepest added folder that holds it plus the path below that folder. The add
only writes the list of added folders, so it does not wait for a running sync
or a wiki build. A source below a hidden folder, or one a `.lilbeeignore`
pattern excludes, stays a source of its own.

A folder can take in a source with the same name: `lilbee add ~/work` after
`lilbee add ~/work/work` gives the documents the names `work/work/...`.

If you move an added folder, add it again at its new place. Its documents keep
their index entries and their names. The files you removed from the folder are
indexed again, because adding a path asks for its removed files back. The same
happens if you edit `config.toml` to point the folder at its new place.

### Manage documents

| Command | Description |
|---------|-------------|
| `lilbee remove manual.pdf` | Remove from the index (source files are always kept) |
| `lilbee remove reports/2024` | Remove every document and held-out file under a folder |
| `lilbee remove '**/*.log'` | Remove every source matching a glob pattern |
| `lilbee chunks manual.pdf` | Inspect how a document was chunked |
| `lilbee sync` | Re-index changed files |
| `lilbee sync --prune-ignored` | Re-index, and drop documents a `.lilbeeignore` now excludes |
| `lilbee rebuild` | Drop the index and re-ingest every document |
| `lilbee export pages.parquet` | Write a per-page text dataset (parquet or jsonl, no vectors). An agent on MCP gives a new file name instead of a path, and the file goes to the `exports` folder of the data folder |
| `lilbee import pages.parquet` | Import a dataset, re-embedding it with the current model |
| `lilbee merge-stores slice0/lancedb slice1/lancedb` | Merge the libraries that hosts built from slices of one corpus into this data folder's library. Any conflict refuses the merge: another embedding model, width or chunk setting, a file with two contents, a slice that did not finish, a library that already exists here. `--corpus DIR` also refuses when a file under `DIR` is in no slice. Every file of a slice found under this data folder's documents folder is read and hashed to catch one that changed since the slice read it, so the merge costs one read of those files; a file that cannot be read refuses the merge, and a source with no file there is listed in the result and not checked. A source that failed or was removed merges as it is. Indexes are rebuilt over the merged rows; concept, wiki and citation tables are not carried over |
| `lilbee reset` | Factory reset. Deletes all documents and data. Refuses while a sync, an import or a wiki build runs on the same library |

A file that fails to ingest is held out of later syncs, and `lilbee status`
lists it. `lilbee remove` also takes held-out files, by name, folder or glob.
The TUI `/delete` takes a held-out file by name, and Tab completes it. A removed
file stays out of every later sync and leaves the status list.
`lilbee sync --retry-skipped` retries failed files and reads partly read files
again. It does not bring a removed file back. To restore a removed file, edit
it, add its path again, or run `lilbee rebuild`.

When OCR fails on some pages of a file, lilbee indexes the text it has and
reports the file as partly read. `lilbee sync`, `lilbee add` and
`lilbee rebuild` print a `Partly read` count and, for each file, one line for
each failed page: `Could not read page 3 of scan.pdf: OCR failed.` When the
page still has native text or text from an embedded image, the line says
`OCR failed (other text kept).` The parser's own error text goes to the debug
log only; run with `--log-level DEBUG` to see it. With `--json`, `partial`
lists each file as `{"name", "pages"}`. Each entry of `pages` is
`{"page", "error", "recovered"}`: the page number from 1, the kind of failure
(`OCR failed`), and whether the page kept other text. `reasons` gives the
reason for each failed or skipped file. `lilbee status` lists the partly read
files in a `Partly read` table of the first 50 files by name, and says how
many of them it shows when there are more; with `--json`, `partly_read` lists
them in the same shape, and `partial_total` counts all of them. The text output
shows the first five failed pages of a file and counts the rest; `--json`
carries all of them. A normal sync does not read a partly read file again.
`lilbee sync --retry-skipped` reads it again, and so does a sync after the
file changes. A later read without failed pages clears the list.

### Wiki

```bash
lilbee wiki build                      # build the wiki from the current index
lilbee wiki build --dry-run            # preview the entity candidates, no LLM calls
lilbee wiki list                       # list pages with type, source count, date
lilbee wiki read <slug>                # print a page's markdown
lilbee wiki citations <page>           # citations a page makes
lilbee wiki citations --source <doc>   # pages citing a source document
lilbee wiki lint                       # find orphan pages, stale links, pending drafts
lilbee wiki synthesize                 # generate cross-source synthesis pages
lilbee wiki drafts list                # list pending drafts
lilbee wiki drafts accept <slug>       # publish a draft (concepts/, entities/, synthesis/, or summaries/)
lilbee wiki drafts reject <slug>       # discard a draft
lilbee wiki index                      # rebuild the browse index (no LLM call)
lilbee wiki generate <slug>            # write one indexed page (one LLM call)
lilbee wiki prune                      # move stale pages to archive/
lilbee wiki wipe                       # delete every generated page and its rows
```

MCP tools mirror the CLI: `wiki_list`, `wiki_read`, `wiki_status`,
`wiki_build`, `wiki_update`, `wiki_synthesize`, `wiki_lint`, `wiki_citations`,
`wiki_drafts_list`, `wiki_drafts_diff`, `wiki_prune`. Accepting and rejecting
drafts is left off MCP on purpose: deciding whether a low-confidence page is
good enough to publish is your call, so use the CLI, the TUI, or the
authenticated HTTP API.

### Memory

Requires memory enabled (`LILBEE_MEMORY_ENABLED=1`, or `/set memory_enabled true`
in the TUI). See
[Memory](#memory) for the full model.

```bash
lilbee memory add "the project uses rust"        # remember a fact
lilbee memory add "answer tersely" --preference  # remember a standing preference
lilbee memory add "uses rust" --shared           # also expose it to agents
lilbee memory list                               # show stored memories
lilbee memory recall "what language"             # recall facts by relevance
lilbee memory remove <id>                        # delete a memory by id
```

### Profiles

A profile is a named set of ingest, OCR, chunking and retrieval settings.
Every write goes to all projects unless you pass `--target project`.

In the TUI, Settings opens on the Profile tab. It lists your values
against the profile's with the reindex cost of each, and saves, updates
or discards them. When a discard reverts a setting the index is built
with, the tab offers a rebuild. Picking another profile shows what
changes before anything is applied. `/profile <name>` does the same from chat, and
`/profile` alone opens the tab.

Manage profiles, on the same tab, opens the profile library. It lists
every profile with its folder, and marks shadowed and broken files with
the reason. Enter applies the highlighted profile, and the keys shown in
the library duplicate, rename, delete, export or import it.
Profiles that ship with lilbee cannot be renamed or deleted.
Every built-in profile except Default shows what it was tested on. The scores are in
[Profile validation](benchmarks/profile-validation.md).

```bash
lilbee profile show                           # this project's profile and your changes to it
lilbee profile list                           # every profile, with credit and broken files
lilbee profile diff "Scanned archive"         # what applying it changes
lilbee profile apply scanned-archive --reindex  # apply, then rebuild when a change needs it or a file is held out
lilbee profile save "Court filings"           # save your settings as a profile and switch to it
lilbee profile update                         # write your settings into the active profile
lilbee profile discard                        # drop your values so the profile's show through
lilbee profile discard --reindex              # same, then rebuild when a removed value needs it
lilbee profile new "Mine" --from research-papers
lilbee profile duplicate "Scanned archive" "My scans"
lilbee profile rename "My scans" "Old scans"
lilbee profile delete "Old scans"
lilbee profile export "Court filings" ./shared/
lilbee profile import ./shared/court-filings.toml --target project
lilbee profile validate court-filings.toml
```

#### Share a profile

To share a profile, export it to a file and send the file. The other
person imports it:

```bash
lilbee profile export "Court filings" ./court-filings.toml
lilbee profile import ./court-filings.toml
```

A profile file can credit its authors and name the corpus it was tuned
on. `lilbee profile list` and the Profile tab show both:

```toml
[profile]
name = "Court filings"
authors = [{ name = "Jane Doe", github = "janedoe" }]
tested_on = "4,000 scanned county court filings"
```

### Analyze

`lilbee analyze` reads your documents and recommends a profile. It
changes nothing until you pass `--apply` or `--save`. No AI model runs:
lilbee extracts the files with OCR off and reads the file types, code
share, scanned pages, tables, lengths and languages. Code, image and
archive files are counted, not read. When there are more than
`analyze_max_files` documents (500 by default), lilbee reads an evenly
spaced sample of them, and the report says how many it read.

The recommendation is the closest built-in profile plus corpus
adjustments, saved as "<built-in> (<project>)". The search language
(`fts_language`) follows the most common language. When there are scans,
the OCR languages (`ocr_language`) come from the text pages, and the
report says so. Your own values and `LILBEE_*` variables stay.

```bash
lilbee analyze                        # the files lilbee indexes; saves nothing
lilbee analyze ~/papers               # any folder, before you add it
lilbee analyze --apply                # save the recommendation and switch to it
lilbee analyze --save "My papers"     # save it under a name without switching
lilbee analyze --apply --target global  # save to the global folder; needs --apply or --save
lilbee analyze --off                  # hide the tip
lilbee --json analyze                 # the report as one JSON object
```

`lilbee init`, `lilbee add` and `lilbee sync` print a one-line tip before ingest
starts while the project is on the Default profile and was never
analyzed. Analyzing, applying any profile, or `lilbee analyze --off`
hides it. Press Ctrl+C to cancel a run; a cancelled run saves nothing.

In the TUI, `/analyze [dir]` (or "Analyze documents" in the command
palette) runs in the task bar. When it finishes, a notice says so and
`/analyze report` opens the report; it never opens over what you are
typing. Apply shows what the profile changes and asks before it
switches; Save only saves it without switching. Both save to the
project's profile folder, or to the global folder when lilbee uses the
global data folder. To pick the folder, run `lilbee analyze --target`.
While you type `/add`,
the argument hint shows the same tip until it is hidden.
`/analyze off` hides it.

### Sessions

See [Sessions](#sessions). Ids accept any unique prefix.

```bash
lilbee sessions list                   # saved conversations, newest first
lilbee sessions show 3f2a              # print a transcript by id prefix
lilbee sessions fork 3f2a              # copy a conversation into a new one
lilbee sessions fork 3f2a --messages 2 # copy only the first two messages
lilbee sessions rename 3f2a "Brake specs"
lilbee sessions delete 3f2a            # asks first; --yes skips the prompt
lilbee sessions export 3f2a > chat.md  # the conversation as markdown on stdout
lilbee sessions export 3f2a -o notes/  # write notes/<title>-<id>.md, owner-only on macOS and Linux
lilbee --json sessions show 3f2a       # transcript + compaction summary as JSON
lilbee --json sessions export 3f2a     # {"id", "markdown"}; with -o, {"id", "path"}
```

### Vault and status

```bash
lilbee init                            # create .lilbee/ in cwd
lilbee status                          # show active data dir, models, counts, newest documents
lilbee status --list-sources           # print every indexed document, one per line
lilbee --global status                 # skip any .lilbee/ and use the platform default
lilbee --data-dir ~/kb status          # use an explicit data dir
```

### Third-party notices

```bash
lilbee licenses                        # print the third-party notices of this executable
```

The executable bundles its dependencies, so a copy that you redistribute must carry their notices. The command prints them from inside the executable. In a pip install, the command says that each dependency keeps its own licence text in its dist-info folder.

### Top-level flags

`--model` / `-m`, `--data-dir` / `-d`, `--global` / `-g`, `--log-level`,
`--json` / `-j`, `--version` / `-V`.

## HTTP server

The HTTP server exposes a REST API that any tool or GUI can hit. By default it
picks a random port and writes it to `<data_dir>/server.port` so callers on
the same machine can discover it. Start it with `lilbee serve`:

```bash
lilbee serve                           # random port
lilbee serve --port 8080               # fixed port
lilbee serve --host 0.0.0.0            # bind all interfaces (default: 127.0.0.1)
```

One server runs per data dir: a second `lilbee serve` against the same
`--data-dir` waits up to fifteen seconds for the first to exit, then stops with an
error (exit code 3) instead of competing for the port file and the model engine. A supervisor
that manages several data dirs (the Obsidian plugin's shared root) can pass
`LILBEE_EXCLUSIVE_SCOPE=<dir>` to extend the same guarantee across all of them;
the refusal then names the data dir the running server is serving. To replace a
running server, ask it to stop with `POST /api/shutdown` (token-authed): it
shuts down as an external SIGTERM would, except that it gives responses in
flight 10 seconds in place of 1 second and exits with status 0. Its locks
release the moment it exits.

The server builds its services (the model provider, the embedder and the library)
before it serves. If that build fails, the server does not start: it writes the error
to its log and exits with status 1. Fix the cause with `lilbee settings`, then start
the server again. A stop signal during the build ends the server with the status of
that signal, as at any other time.

Every route needs a key, reads included, `GET /api/health` among them. The daemon
makes two at each start and writes them to `server.json` (mode `0600` on macOS and
Linux) next to the port file:

- **Your key** opens every route. `lilbee token` prints it.
- **The key for agents** opens the lilbee tools at `/mcp`, the models at `/v1` and
  `GET /api/health`. Each other route answers it with 403. `lilbee launch` and
  `lilbee agent-config` hand it out, and `lilbee token --agent` prints it.

An agent that has only its own key cannot act as you. The key does not stop an agent
that can read your files or run programs as you, because it can read your key in
`server.json`. Run such an agent in a sandbox or as another user.

The surface covers search (with SSE streaming variants for `ask` and `chat`),
document lifecycle, crawling, model management, memory
(`GET`/`POST`/`PATCH`/`DELETE /api/memories`, when memory is enabled),
profiles (`/api/profiles`: list, show, the active profile, diff, apply,
and every profile file operation; `POST /api/profiles/{name}/apply?reindex=true`
also rebuilds the index when the profile needs it, like
`lilbee profile apply --reindex`, and streams the `/api/sync` events;
`POST /api/profiles/discard?reindex=true` does the same for a discard),
saved conversations (`/api/sessions`: list, read, create, append, fork,
rename, delete, the compaction summary, and `GET /api/sessions/{id}/markdown`
for a markdown export whose `Content-Disposition` header names the file),
configuration (including a defaults
endpoint that powers per-setting reset), and status/health. The
Obsidian plugin uses the `/api/source` endpoint for vault-aware source
retrieval. Interactive REST API docs live at `/schema/redoc` when the server
is running, and the full OpenAPI schema is published at the
[REST API reference](https://lilbee.sh/api/). (Note: this is the HTTP server
reference. A Python-library API reference is still being written; for now,
the source under `src/lilbee/` is the canonical reference.)

The server settings, such as `LILBEE_SERVER_PORT`, are in the [settings reference](settings.md#file-and-environment-only).

A partly read file is an indexed file with at least one page whose OCR
failed. Each failed page is `{"page", "error", "recovered"}`: the page number
from 1, the kind of failure (`OCR failed`), and whether the page kept native
text or text from an embedded image. The parser's own error text goes to the
debug log only. The API reports partly read files in these places:

- The `done` event of `POST /api/sync`, and `sync` in the `done` event of `POST /api/add` and `POST /api/add/upload`: `partial` lists each partly read file as `{"name", "pages"}`, where `pages` holds its failed pages, and `reasons` maps each failed or skipped file to its reason.
- The `file_done` progress event: `status` is `ok`, `partial`, `skipped` or `error`. The `sync_done` event carries a `partial` count, and `batch_progress` uses the `partial` status for the same files.
- `GET /api/status`: `partly_read` lists the partly read files as `{"name", "pages"}`, the first 50 by name, and `partial_total` counts all of them.
- `GET /api/documents`: each document carries `ocr_page_failures`.

`POST /api/sync` with `{"retry_skipped": true}` reads the partly read files again.

If the embedding model of another server is not available, `GET /api/health` and `GET /api/status` carry an `embedder_unavailable` entry in `warnings`, and health reports `embed_ready` as `false`. Health does not wait for a server that hangs. It reports this after the server is two seconds late.

### Running as a service

For tools that talk to lilbee's HTTP REST API all day (the Obsidian plugin, custom GUIs, anything hitting `/api/*`), your OS launcher can keep the HTTP server warm so requests skip the cold-start. This is the only lilbee surface designed for that pattern; the TUI, `lilbee chat`, the MCP server, and the rest of the CLI cold-start and exit on every invocation by design.

Pull at least one chat and embedding model first (`lilbee model pull <name>`). The daemon will start without one, but `/api/*` requests fail until a model is available. All recipes pin the server to `127.0.0.1:42697`.

**macOS (Homebrew):**

```bash
brew services start lilbee
```

**Linux (Arch / AUR, systemd):**

```bash
systemctl --user enable --now lilbee
```

On a headless server (no graphical login session), also run `loginctl enable-linger $USER` so the service survives logout.

**NixOS:** add the module to your `configuration.nix`:

```nix
{
  imports = [ lilbee.nixosModules.lilbee ];
  services.lilbee.enable = true;
}
```

## Data locations

lilbee resolves the data directory in this order (highest priority first):

| Priority | Method | Example |
|----------|--------|---------|
| 1 | `--data-dir` flag or `LILBEE_DATA` env var | `lilbee --data-dir ~/my-kb status` |
| 2 | `.lilbee/` directory (walks up from cwd) | Created by `lilbee init` |
| 3 | `--global` flag (skip `.lilbee/`, use platform default) | `lilbee --global status` |
| 4 | Platform default | See table below |

### Platform defaults

| Platform | Path |
|----------|------|
| macOS | `~/Library/Application Support/lilbee/` |
| Linux | `~/.local/share/lilbee/` |
| Windows | `%LOCALAPPDATA%/lilbee/` |

### What the data directory holds

The data directory holds your documents, the search index, `config.toml`
and the logs. Four locations stay outside it and are shared by every data
directory:

| Location | Platform default | Variable that moves it |
|----------|------------------|------------------------|
| Models folder (also the Hugging Face cache) | `models/` in the platform data folder | `LILBEE_MODELS_DIR` |
| Engines folder | `engines/` next to the models folder | follows `LILBEE_MODELS_DIR` |
| Machine engine slot | `engine/<host name>/` in the platform state folder | `LILBEE_ENGINE_DIR` |
| GGUF metadata cache | the platform cache folder | `XDG_CACHE_HOME` (Linux), `HOME` (macOS) |

The host name folder keeps two hosts that share one home folder apart. If you rename a Mac, lilbee starts one new engine folder for the new name.

A model you pull once is available to every data directory. To isolate a
run fully, set `LILBEE_DATA`, `LILBEE_MODELS_DIR` and `LILBEE_ENGINE_DIR`
to new folders. On Linux, also set `XDG_DATA_HOME`, `XDG_STATE_HOME` and
`XDG_CACHE_HOME`. On macOS, set `HOME`. On Linux, lilbee ignores a relative
or empty value for these three variables and uses the default folder.

Run `lilbee init` to create a `.lilbee/` directory in your project. It
contains `documents/` (your indexed files), `data/` (the search index), a
`.gitignore` that excludes `data/` and `exports/`, and a commented
`.lilbeeignore` to fill in.

## Config file

Every persisted lilbee setting lives in a single TOML file at
**`<data-dir>/config.toml`**. For the platform default that's
`~/.local/share/lilbee/config.toml`; for a project, it's `.lilbee/config.toml`
next to your code. Same file, same shape, regardless of which data dir you're
on; the path just follows wherever the data dir is resolved to.

Every setting is a top-level key, named as in the
[settings reference](settings.md). The file has no section tables for settings.
The only table is `[profile]`, which the `lilbee profile` commands write. Example:

```toml
# .lilbee/config.toml

chat_model = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
theme = "rose-pine"
top_k = 12
max_distance = 0.6
reranker_model = "Qwen/Qwen3-Reranker-0.6B-GGUF/qwen3-reranker-0.6b.Q8_0.gguf"
temperature = 0.2
num_ctx_max = 32768
```

You don't have to write the file by hand: the TUI's `/settings` screen, the
`/set <key> <value>` slash command and `lilbee settings set <key> <value>` all persist to it, and the equivalent
`LILBEE_<KEY>=...` env vars override individual values at runtime without
touching the file.

## Environment variables

Every setting except `linked_roots` is also an environment variable, named
`LILBEE_` plus the setting in upper case: `top_k` is `LILBEE_TOP_K`, `wiki` is `LILBEE_WIKI`. An
environment variable applies to the process you launch and does not persist;
`/settings` and `config.toml` persist.

A handful of variables are not settings and so have no `config.toml` entry:
`LILBEE_DATA` (the data directory), `LILBEE_LOG_LEVEL`, `LILBEE_ENGINE_DIR`,
`LILBEE_TOKEN`, and a few ingest and debugging knobs. The settings reference
lists them under
[Environment-only variables](settings.md#environment-only-variables).

**[docs/settings.md](settings.md) lists every setting**, with its type, default,
help text, and a column per surface saying whether the TUI, MCP, HTTP API, or
CLI can change it. It is generated from lilbee's own configuration fields, so it
never drifts from the code.

An agent cannot change a setting that names a folder, a program or an address, such as
`documents_dir`, `llama_server_path` or `ollama_base_url`, or the system prompts
`rag_system_prompt` and `general_system_prompt`. You change those yourself.
[Who can change a setting](settings.md#who-can-change-a-setting) lists them. An app that uses
the HTTP API, such as the Obsidian plugin, cannot change `llama_server_path`,
`crawl_browser_extra_args` and `linked_roots`. Set the first two on the computer that runs
lilbee. `lilbee add` and `lilbee remove` maintain `linked_roots`.

When an agent opens a folder with `lilbee_init`, its session ignores these settings in the
`.lilbee/config.toml` of that folder and names them in a warning.

To use a Hugging Face mirror, set `HF_ENDPOINT` to its address before you start
lilbee. The model catalog, the model downloads and `lilbee self-check` then use
the mirror, and your Hugging Face token, if you have one, goes to the mirror too.

If the Hugging Face library cannot read or use the value of `HF_ENDPOINT`,
`HF_HUB_ETAG_TIMEOUT` or `HF_HUB_DOWNLOAD_TIMEOUT`, lilbee names the setting
when a command needs Hugging Face, and no request goes to another server.
Commands that do not need Hugging Face work.

## Optional extras

Extras exist only on a `pip` or `uv` install. If you installed a bundled build
(standalone binary, Homebrew, AUR, Nix, Docker, Flatpak, Snap, Scoop) all three
are already inside it and none of this applies to you. If a bundled build
reports a missing engine, install it again: `brew reinstall lilbee` on
Homebrew, `npm install -g lilbee` on npm, or a fresh download of the
standalone binary.

The model engine is not an extra. Run `lilbee engine install` to get the
`llama-server` that runs your models, or let lilbee install it the first time a
model needs it. `[graph]`, `[crawler]` and `[providers]` add capabilities you
can happily live without.

<details>
<summary><strong>pip / uv: installing the engine</strong></summary>

Install lilbee, then install the engine pack:

```bash
pip install --pre lilbee
lilbee engine install
```

The command downloads the pack for your hardware into lilbee's engine cache and
checks its digest. Packs exist for Apple silicon (Metal), NVIDIA on Linux and
Windows (CUDA), AMD and Intel GPUs on Linux and Windows (Vulkan), AMD GPUs on
Linux (ROCm), and x86_64 Linux and Windows (CPU). lilbee picks the CUDA pack
when it finds a usable NVIDIA driver. Next it picks the ROCm pack for a Linux
computer with a supported AMD GPU, then the Vulkan pack for AMD or Intel graphics.
The ROCm pack needs the NUMA library on the computer: install `numactl-libs` on
Fedora and RHEL, or `libnuma1` on Debian and Ubuntu. Without the library, an
Instinct card (MI200, MI300 or MI350) gets the CPU pack, and a Radeon card gets
the Vulkan pack. The ROCm pack is experimental: it was not run on an AMD GPU.
The Vulkan pack needs the Vulkan loader on Linux:
install `vulkan-loader` or `libvulkan1`. Without it, the computer gets the CPU
pack. If you skip the command, lilbee runs the
same install the first time a model needs an engine. A computer with no network
needs the pack copied into the `packs` folder of the engine cache by hand. The
error from a failed download names the file to copy.

**Your own engine.** No pack exists for Linux on ARM, Windows on ARM, or Intel
Macs. On a computer with AMD or Intel graphics that no pack can use, lilbee
installs the CPU pack and logs a warning that names the GPU vendor. On those
computers, use a bundled build, or run your own `llama-server`. Build `llama-server` from llama.cpp for your hardware. For ROCm,
build with `GGML_HIP=ON`. For Vulkan, build with `GGML_VULKAN=ON`. Install
lilbee with any of these commands. Then set `LILBEE_LLAMA_SERVER_PATH` to the
binary.

```bash
pip install --pre lilbee                       # pip
uv tool install --prerelease=allow lilbee      # uv tool install
uv pip install --prerelease=allow lilbee       # a uv venv
pipx install --pip-args=--pre lilbee           # pipx
export LILBEE_LLAMA_SERVER_PATH=/path/to/llama-server
```

</details>

<details>
<summary><strong>pip / uv: the graph, crawler and providers extras</strong></summary>

These pull heavier dependencies, so they are opt-in:

```bash
# pip
pip install --pre 'lilbee[graph]'      # concept graph: topic clustering + search boosting
pip install --pre 'lilbee[crawler]'    # web crawling: index websites alongside local docs
pip install --pre 'lilbee[providers]'    # remote providers: connect to any SDK-backed provider

# uv tool
uv tool install --prerelease=allow 'lilbee[graph]'
uv tool install --prerelease=allow 'lilbee[crawler]'
uv tool install --prerelease=allow 'lilbee[providers]'
```

Install several at once:

```bash
# uv tool
uv tool install --prerelease=allow 'lilbee[graph,crawler,providers]'

# pip
pip install --pre 'lilbee[graph,crawler,providers]'
```

</details>

**NVIDIA users**: the default Vulkan build works, but the CUDA flavour is
faster and dodges the Vulkan-loader crash that affects NVIDIA-on-Windows
setups. Same `lilbee` command, links straight against your NVIDIA driver:

```bash
brew install tobocop2/tap/lilbee-cuda
paru -S lilbee-cuda
nix run github:tobocop2/lilbee#lilbee-cuda
pip install --pre lilbee   # devs; downloads the CUDA engine pack
```

The `lilbee-cuda` AUR package conflicts with `lilbee` and provides it, so
`paru -S lilbee-cuda` swaps automatically. On Homebrew, run `brew
uninstall lilbee` first because the two formulas both ship a `lilbee`
binary. For older drivers swap `cu125` for `cu124` or `cu121` (run
`nvidia-smi` to see which matches). cu121 and cu124 are
direct-download only; cu125 is the variant fanned out to the package
managers.

On a CPU without AVX2 (pre-2013 Intel, pre-Zen AMD) that has an NVIDIA GPU,
install `lilbee-compat-cuda` instead. It is the compat build with CUDA 12.4
bundled, so it needs NVIDIA driver 550+ on Linux and 551.61+ on Windows. It
conflicts with `lilbee` and provides it, like the other variants:

```bash
brew install tobocop2/tap/lilbee-compat-cuda
paru -S lilbee-compat-cuda
nix run github:tobocop2/lilbee#lilbee-compat-cuda
scoop install lilbee-compat-cuda
flatpak install tobocop2 io.github.tobocop2.lilbee.compat-cuda
docker run --rm --gpus all ghcr.io/tobocop2/lilbee:compat-cuda --help
```

The snap and the raw binaries are on the release page
(`lilbee-compat-linux-x86_64-cu124.snap`, `lilbee-compat-linux-x86_64-cu124`
and `lilbee-compat-windows-x86_64-cu124.exe`). The npm launcher picks the
Windows build on its own when it finds no AVX2 and a driver with CUDA 12.4 or
newer.

While 0.6.66 is in beta, the `--pre` flag (or uv's `--prerelease=allow`) is
required on every install.

Cross-encoder reranking is built in (no extra required); see
[Cross-encoder reranking](#cross-encoder-reranking) below.

---

### Concept graph

Builds a topic map of your documents at index time. Related concepts are linked
in a co-occurrence graph, which is used to boost search results and expand
queries with related terms, all without extra LLM calls.

**What it does:** Extracts noun phrases from every chunk using spaCy, computes
PMI co-occurrence weights between concepts, and clusters them with the Leiden
algorithm. At search time, queries are expanded with graph neighbors and
results overlapping query concepts get a relevance boost.

**When to use it:** Large corpora (100+ documents) where the same topics
appear across multiple files. The graph helps surface connections that pure
vector similarity misses. For example, finding "deployment" documents when
searching for "CI/CD" because those concepts co-occur frequently.

**Install:** `pip install --pre 'lilbee[graph]'` or
`uv tool install --prerelease=allow 'lilbee[graph]'`

**Configuration:**

```bash
export LILBEE_CONCEPT_GRAPH=true              # enable (default: true when deps installed)
export LILBEE_CONCEPT_BOOST_WEIGHT=0.3        # how much concept overlap matters (0.0-1.0)
export LILBEE_CONCEPT_MAX_PER_CHUNK=5         # max concepts extracted per chunk (default)
```

The graph is built automatically during `lilbee sync`. No extra commands
needed; search results are boosted transparently. If you turn the graph on for
a library that is already indexed, the next sync builds it for the documents
already there. You do not need to rebuild the index. If that sync stops part
way, the sync after it continues with the documents it did not reach and then
clusters the graph. The sync logs a line when it starts this work and one after
each batch of 50 documents.

Based on: Microsoft Research's LazyGraphRAG technique, Church & Hanks 1990
(PMI), Traag et al. 2019 (Leiden).

---

### Web crawling

Index web pages alongside your local documents. Crawl single pages or follow
links recursively.

**What it does:** Fetches web pages over HTTP, or through a headless Chromium
for pages that need JavaScript, extracts markdown content, and indexes it. Supports recursive crawling with
configurable depth, concurrent fetching, live progress, cancel, per-domain
rate-limit + retries on HTTP 429/503, and SSRF protection against internal
network access.

**When to use it:** When your library spans both local files and web content
such as documentation sites, wikis, or internal tools. Crawled content is
hash-tracked so re-crawling only re-indexes changed pages.

**Install:** `pip install --pre 'lilbee[crawler]'` or
`uv tool install --prerelease=allow 'lilbee[crawler]'`

**Usage:**

```bash
# Single page (no --crawl)
lilbee add https://docs.example.com/guide

# Whole-site crawl (recursive, unbounded by default)
lilbee add https://docs.example.com --crawl

# Cap depth or page count
lilbee add https://docs.example.com --crawl --depth 2 --max-pages 200

# Multiple URLs
lilbee add https://docs.example.com https://wiki.example.com
```

Also available via MCP (`crawl`), REST API (`POST /api/crawl`), and TUI
(`/crawl`). The MCP tool defaults to a single page (`depth=0`); agents pass a
depth, or `depth=null` for the whole site.

**Sites that need a login:** `lilbee add` takes `--authorization`, `--username`,
`--password` and `--cookie`. The TUI crawl dialog (`/crawl`) has a field for each.
The REST body takes a `login` object with the same four fields. The MCP `crawl`
tool takes them as four parameters. A login goes to one host only: the host of
the URL, and never to a host a page links or redirects to. If one `lilbee add`
command has a login and URLs on more than one host, lilbee refuses the command.
Add the URLs of each host in their own command. A login you give for one crawl is
never saved to `config.toml` or the crawl record. The MCP `add` tool does not take
a login.

To keep a login for a site, set it in the settings: `crawl_login_host` names the
one host as a bare host name, with an optional port and no scheme or path, and
`crawl_authorization`, `crawl_username`, `crawl_password` and `crawl_cookie` hold
the login. The TUI settings screen masks the secret ones, and
`GET /api/config` and the logs never show them. Each has an environment variable,
for example `LILBEE_CRAWL_COOKIE`, which keeps a secret out of shell history.
lilbee sends the stored login only to a crawl whose URLs are all on
`crawl_login_host`, from every entry point. The match ignores the scheme and the
port, as crawlberg does, so the login also goes to `http://` URLs and to other
ports of that host. For any other crawl, lilbee sends none of it, and `lilbee add`
prints a note. The MCP `add` result carries the same note as `login_note`. A login
you give for one crawl wins over the stored login for the same field.

```bash
export LILBEE_CRAWL_LOGIN_HOST=wiki.example.com
export LILBEE_CRAWL_COOKIE='session=<id>'
lilbee add https://wiki.example.com/space --crawl
```

**Configuration (all optional):**

```bash
# Global ceilings. Unset = no cap. Explicit --depth/--max-pages always win.
export LILBEE_CRAWL_MAX_DEPTH=3          # cap link-following depth
export LILBEE_CRAWL_MAX_PAGES=1000       # cap total pages

# Pacing within a single crawl.
export LILBEE_CRAWL_MEAN_DELAY=0.5       # seconds each concurrent request waits
export LILBEE_CRAWL_MAX_DELAY_RANGE=0.5  # random jitter on top
export LILBEE_CRAWL_CONCURRENT_REQUESTS=3

# Per-domain rate-limit + retries on HTTP 429/503.
export LILBEE_CRAWL_RETRY_ON_RATE_LIMIT=true
export LILBEE_CRAWL_RETRY_BASE_DELAY_MIN=1.0
export LILBEE_CRAWL_RETRY_BASE_DELAY_MAX=3.0
export LILBEE_CRAWL_RETRY_MAX_BACKOFF=30.0
export LILBEE_CRAWL_RETRY_MAX_ATTEMPTS=3

# Other.
export LILBEE_CRAWL_TIMEOUT=30           # per-page timeout (seconds)
export LILBEE_CRAWL_MAX_CONCURRENT=0     # 0 = CPU count (top-level concurrency)
export LILBEE_CRAWL_SYNC_INTERVAL=30     # seconds between periodic syncs during crawl
```

---

### Remote providers (SDK backend)

Connect to hosted or local OpenAI-compatible LLM backends alongside lilbee's
managed local llama-server engine.

**What it does:** Routes chat and embedding calls to any provider reachable
via the SDK backend. The routing provider automatically detects which models
are available locally vs. remotely and routes each call to the right backend.

**When to use it:** When you want a frontier model for chat while keeping
embeddings local for privacy, or to surface models from a local
OpenAI-compatible daemon alongside lilbee's native GGUF models.

**Install:** `pip install --pre 'lilbee[providers]'` or
`uv tool install --prerelease=allow 'lilbee[providers]'`.

**Configuration:**

```bash
export LILBEE_LLM_PROVIDER=auto          # "auto" routes between local and remote
export LILBEE_OLLAMA_BASE_URL=http://localhost:11434  # Ollama URL (blank = default)
export LILBEE_LM_STUDIO_BASE_URL=http://localhost:1234/v1  # LM Studio URL (blank = default)
export LILBEE_LLM_API_KEY=sk-...         # API key for a remote endpoint or local server
export LILBEE_CHAT_MODEL=your-model      # any remotely-supported model name
```

Provider options: `auto` (default; native GGUF models run on the local managed
llama-server fleet, remote model names route to the SDK backend) and `remote`
(everything goes to an external OpenAI-compatible endpoint).

`LILBEE_LLM_API_KEY` goes only to the remote endpoint and to local model
servers. A hosted model (Anthropic, Gemini, OpenAI, and so on) needs its own
provider key, for example `LILBEE_GEMINI_API_KEY`. lilbee never sends
`LILBEE_LLM_API_KEY` to a hosted provider.

---

## Tuning GPU placement

By default lilbee decides which GPUs each model goes on automatically. It
bin-packs all four roles (chat, embed, rerank, vision) across your available
GPUs and tensor-splits anything too large for one card.

If you want to pin specific models to specific cards, you can set a placement
spec. The spec is a JSON object with one entry per role you want to control:

```json
{
  "chat":   { "devices": [0, 1], "tensor_split": [1, 1] },
  "embed":  { "devices": [2] },
  "rerank": { "devices": [2] },
  "vision": { "devices": [3] }
}
```

Each role takes `devices` (GPU indices), an optional `tensor_split` list for
spreading a single model across cards, and an optional `replicas` count for the
embed and vision roles. Omit a role and the auto planner handles it.

**To see what the auto planner would assign** (without changing anything):

```bash
lilbee placement preview
```

**To apply a spec from a file:**

```bash
lilbee placement set --spec placement.json
```

**To see the current spec** (or confirm auto is active):

```bash
lilbee placement show
```

The output names the engine backend under the GPU table. If it says `unknown`,
the device probe of the named engine did not answer. Run `lilbee engine list`.
Then run `lilbee engine install` to repair the engine. A host with no usable GPU
says `cpu`. An engine with no device listing prints no backend line.

**To go back to automatic:**

```bash
lilbee placement clear
```

The same operations are available in the TUI under the Placement screen and over
MCP (`set_placement`, `clear_placement`). Applying or clearing placement rebuilds
the shared fleet, so over HTTP `PUT`/`DELETE /api/placement` are refused by
default. Set `allow_http_placement` (or `LILBEE_ALLOW_HTTP_PLACEMENT=1`) to enable
them on a single-client or owned deployment, such as the Obsidian plugin's managed
server or a personally-owned pod where you run `lilbee serve` yourself. The spec
persists across restarts.

If a card that a pinned placement names is gone (after a hardware change, for
example), lilbee places every role automatically and says which pins it dropped.
The saved spec stays as it is, so the pins apply again when the card is back. An
`auto` target does not change this.

If the spec names a `cpu`, `npu` or `gpu` target, lilbee does not fall back for a
gone card. It refuses only the role on that card, names the reason, and serves the
other roles.

If a pinned role is too big for its card and the spec holds an `auto`, `cpu` or
`npu` entry, lilbee refuses that role, names the reason, and serves the other
roles. If every entry is on a card, lilbee places every role automatically.

`lilbee placement clear` returns to automatic placement.

### Memory budget

How much of each card, and of host RAM, the planner is allowed to promise.
Defaults suit most machines; these exist for the cases where they don't.

| Setting | Env var | Default | Description |
|---------|---------|---------|-------------|
| `usable_vram_fraction` | `LILBEE_USABLE_VRAM_FRACTION` | `0.9` | Share of a card's free VRAM the planner may fill. Below `0.9`, it is a share of the whole card: see [A share below 0.9](#a-share-below-09). The rest absorbs driver overhead and allocator fragmentation, which the engine's own report does not include. Range 0.5–1.0 |
| `system_memory_reserve_gb` | `LILBEE_SYSTEM_MEMORY_RESERVE_GB` | `4.0` | Host RAM held back from any model that offloads to system memory, so the OS and everything else keep room. It is not a reserve for one server: set `memory_reserve_gb` on a [preset](presets.md#the-memory-reserve) for that. Range 0–64 |
| `gpu_memory_fraction` | `LILBEE_GPU_MEMORY_FRACTION` | `0.75` | Fraction of the card chat sizes its KV cache against. Keep it at or below `usable_vram_fraction`; raising it past that only shrinks what chat is charged |

Raise `usable_vram_fraction` toward `1.0` on a dedicated box with nothing else
on the card. Lower it if loads fail with out-of-memory despite the planner
reporting the model fits.

Lower `system_memory_reserve_gb` on a machine with a lot of RAM and nothing else
running, if a model that offloads to host memory is being refused.

Both are writable at runtime through `/settings`, `lilbee settings set`, and MCP.

**If a model needs more memory than is free:** lilbee starts it and warns you.
The warning names the model, what the start needs and what is free. Close other
programs or use a smaller model if it swaps or runs slowly. `lilbee ask` shows
the warning before the model loads, and the terminal app shows it while the
engine loads. The server writes it to its log. On a running server,
`GET /api/placement` and
the MCP placement tools list each such role in `low_memory`.

**If a model is refused for memory it looks like it should have:** run
`lilbee placement preview` to see what the planner budgeted. Each role row shows
its `charge`: the memory the planner charges for one instance of the role, on a
card for a GPU role and in system memory for a CPU role. `GET /api/placement`
returns the same figure as `charge_bytes`, or `null` when the planner has no
charge for the role. The planner charges
free VRAM rather than the card's total, so another process holding memory shows
up here. On a partially offloaded model, check `system_memory_reserve_gb` too:
the host side is budgeted separately from the card.

**If a load dies of out-of-memory,** lilbee re-plans that role smaller and
retries rather than respawning the same launch. Repeated shrink-and-retry
messages for one model mean the estimate is too optimistic for that card;
lowering `usable_vram_fraction` fixes it more directly than pinning placement.

#### A share below 0.9

Below the default of `0.9`, the rest of the card stays free, also when a chat model is
larger than the card and the engine runs part of it from system memory. The rest is a
share of the whole card, and never less than 1 GiB for such a model. At `0.5`, a
24 GiB card keeps 12 GiB free. If another program holds 9 GiB of it, 3 GiB are left
for the models.

For a model that you pin to a card, the limit is the share of the free memory. A pinned
chat model within that limit can still be too large for the rest to stay free. Then the
engine runs part of it from system memory.

At `0.9` and above, a chat model that is larger than the card fills it up to the last
1 GiB. So there is a step at the default: on a 24 GiB card, `0.89` keeps 2.6 GiB free
and `0.9` keeps 1 GiB.

### Use another llama-server build

Set `llama_server_path` (`LILBEE_LLAMA_SERVER_PATH`) to any llama-server binary, for example a CPU build of ik_llama.cpp:

```bash
git clone https://github.com/ikawrakow/ik_llama.cpp
cd ik_llama.cpp
git checkout 229c703c4c948382e634a0c563a049740ceac3ff
cmake -B build -DGGML_NATIVE=OFF
cmake --build build -j --target llama-server
LILBEE_LLAMA_SERVER_PATH=$PWD/build/bin/llama-server lilbee
```

lilbee reads the `--help` text of the binary once. It writes an optional flag (`--flash-attn`, `--cache-type-k`, `--cache-type-v`, `--batch-size`, `--ubatch-size`, `--mmproj`, `--override-tensor`, `--threads`, `--jinja`, `--reasoning-format`, `--no-prefill-assistant`, `--pooling`, `--kv-unified`, `--device`, `--tensor-split`, `--no-context-shift`, `--sse-ping-interval`, `--ctx-checkpoints`, `--cache-ram`, `--moe-cache-mib`, `--cache-reuse`, `--no-webui`) only if the help lists it. For each flag the build lacks, lilbee logs one warning that names the flag and the effect, and the launch continues. The one exception is `--pooling` for a cross-encoder reranker, described below.

These rules keep the launch safe:

- If the binary prints no help text, lilbee writes every optional flag and logs one warning.
- lilbee always writes `--embeddings` for an embedding model and for a reranker. It does not check the help text for this flag. A build that lacks it stops with its own error.
- A cross-encoder reranker needs `--pooling`. If the help text does not list it, lilbee refuses to load the reranker and names the build and the flag. Chat and embedding models still load. Set `reranker_type` to `llm` to rerank with such a build.
- A build whose help text does not list `--device` or `--tensor-split` gets neither flag. Placement across several GPUs then does not apply to that build.
- A build whose help text lists `--no-context-shift` starts with context shift off. llama.cpp already starts that way. ik_llama.cpp starts with context shift on, and then cuts a prompt that is longer than the context and can abort in its sampler. With the flag, the server refuses such a prompt with HTTP 400 and stays up.
- lilbee writes `--sse-ping-interval 30`, so the server sends a keep-alive comment every 30 seconds while it reads a long prompt. The chat client ends a stream that is silent for 120 seconds after the headers. A `LLAMA_ARG_SSE_PING_INTERVAL=-1` in the environment does not turn the comment off, because the flag wins. If the help text does not list the flag, the launch goes without it, and a prompt that takes more than 120 seconds to read ends the stream on that build.
- Every launch starts with `--no-webui`, so the engine serves no web page on its loopback port. A chat launch also sends `--cache-reuse 256`: when a client resends a long prompt with an edit in the middle, the engine moves the unchanged chunks in its cache and does not process them again. The engine turns this off for a model that cannot shift its cache and for a vision launch.
- A chat launch on a discrete card with at least one layer on it sends `--ubatch-size 1024`, up from the engine default of 512, so long prompts prefill faster. The memory estimate uses the same value. A chat launch on shared memory keeps the default.
- When the launch keeps experts in system memory (`cpu_moe` or `n_cpu_moe`) and chat sits on one discrete card with a layer on it, lilbee sends `--moe-cache-mib` with the card memory that the estimate, the other models on the card and the engine fit margin leave free. The engine keeps the most used experts there. The plan counts the cache as memory the chat model holds on the card. No flag is sent when nothing is left, or when the launch has no memory estimate, such as the self-check.
- The engine keeps idle prompts and context checkpoints in system memory: up to 8 GiB of prompts, and 32 checkpoints a slot, by default. lilbee bounds both. A chat, vision or LLM reranker launch keeps at most 4 checkpoints a slot (`--ctx-checkpoints`), and a prompt cache (`--cache-ram`) of half the system memory that the plan leaves free, shared among those launches, at most 8 GiB each. The room is installed memory less the system reserve and what the loaded models hold, so the same plan writes the same flags every time. An embedding model and a cross-encoder reranker get `--cache-ram 0`. If the plan leaves no room, the model still loads with `--cache-ram 0`, and lilbee logs one warning: a conversation that returns after another one then reprocesses its whole prompt. If the room holds no checkpoint for a model that makes them, lilbee logs one warning that each turn reprocesses the whole conversation, also when the prompt cache stays.

An ik_llama.cpp build does not list `--list-devices`. lilbee then reads the GPU list from the Vulkan loader of the computer. The ik_llama.cpp README lists ROCm, Vulkan and Metal as unsupported, so use a CPU or CUDA build. The CPU build of the commit below answered chat and embed requests from lilbee.

The help text of ik_llama.cpp commit 229c703c4c948382e634a0c563a049740ceac3ff (2026-11-03) lists `--flash-attn`, `--cache-type-k`, `--cache-type-v`, `--batch-size`, `--ubatch-size`, `--mmproj`, `--n-cpu-moe`, `--cpu-moe`, `--threads`, `--jinja`, `--reasoning-format`, `--no-prefill-assistant`, `--pooling`, `--memory` and `--no-context-shift`. It does not list `--device`, `--tensor-split`, `--kv-unified`, `--list-devices` or `--load-mode`. It lists the embedding flag as `--embedding(s)`.

---

## Cross-encoder reranking

Built-in. Re-scores retrieval candidates with a cross-encoder for precision on
the top results. Unlike the extras above, no extra install is required;
reranking is off by default and turns on as soon as you set
`LILBEE_RERANKER_MODEL` (or pick a reranker from `/settings`).

**What it does:** After hybrid search (BM25 and vector arms fused into one
canonical relevance score) returns candidates, a GGUF cross-encoder scores
each `(query, chunk)` pair and results are blended with position-aware
weights. Top-ranked candidates keep more of the original ranking;
lower-ranked candidates trust the reranker more.

**When to use it:** When you need high-precision answers and are willing to
trade roughly 200 to 500 ms per query. Most useful with large candidate sets
where top-5 ordering matters.

**Configuration:**

```bash
export LILBEE_RERANKER_MODEL="bge-reranker-v2-m3"   # any GGUF reranker
export LILBEE_RERANK_CANDIDATES=20                  # how many candidates to rerank
```

Without a reranker set, fused hybrid search already provides good results for
most use cases.

Based on: Nogueira & Cho 2019 (Passage Re-ranking with BERT), Burges et al.
2005 (Learning to Rank).

---

## Semantic chunking

Off by default. lilbee ships with two chunking strategies; which one serves you
depends on what you're indexing.

**Fixed-size (default).** Breaks documents into roughly equal token windows
with overlap. Fast, deterministic, works well on code, reference manuals, user
guides, API specs, and anything with clear structural boundaries. The
assumption is that each chunk only needs to be coherent enough for retrieval,
and the model will handle the rest from a small window of context.

**Semantic.** Uses embedding similarity to detect topic
boundaries and splits there instead of at fixed sizes. Each chunk tends to
represent one coherent thought rather than an arbitrary slice through one. The
benefit shows up on prose-heavy material: novels, essays, long-form research
papers, interview transcripts, qualitative research notes, anything where an
argument develops across paragraphs. When you ask a question, the retrieved
chunk is more likely to contain the full section that matches rather than the
first half of it plus unrelated setup.

**Trade-off:** Enabling semantic chunking triggers a one-time download of
xberg's ONNX embedding model (separate from the chunk-to-vector embedder)
and runs roughly 9x more downstream embedding calls during indexing. Indexing
takes longer; retrieval latency is unchanged.

### How to enable it

Three equivalent paths:

```bash
# Environment variable
export LILBEE_SEMANTIC_CHUNKING=true

# TUI /set command (interactive)
/set semantic_chunking true
```

```toml
# config.toml in your .lilbee/ vault
semantic_chunking = true
```

After enabling, run `lilbee rebuild` so existing documents are re-chunked
under the new strategy. New documents added from that point use semantic
chunking automatically.

### Tuning

```bash
export LILBEE_TOPIC_THRESHOLD=0.75   # cosine threshold for topic boundaries (0.0-1.0)
```

---

## OCR

OCR is how lilbee gets text out of scanned PDFs and images. It's one step in
indexing, not a substitute for it: however the text comes out (a native parser,
Tesseract, or a vision model), it still gets embedded, so you still need an
embedding model installed.

Two settings decide what happens to scanned pages. `ocr` decides whether
pages are read, and `vision_model` decides which engine reads them.

| `ocr` | TUI label | Effect |
|---|---|---|
| `auto` (default) | Read | Reads each page that has no usable text, and keeps the text of every other page. A PDF with usable text on every page is not read. See [Which PDF pages get OCR](#which-pdf-pages-get-ocr). |
| `all` | Read every page | Reads every page, text layers included, in every file lilbee extracts. To re-read files that are already indexed, run `lilbee rebuild --ocr all`. |
| `off` | Skip | Reads no page. A scanned PDF or image is skipped, and a PDF with some scanned pages is indexed without them, with a warning that names those pages. |

To change it for one run, pass `--ocr auto|all|off` to `lilbee add`,
`lilbee sync` or `lilbee rebuild`. The `ocr` field on `POST /api/add` and
`POST /api/sync`, the `ocr` query parameter on `POST /api/add/upload`, and the
`ocr` argument of the MCP `add` and `sync` tools do the same for one request.
In the chat, `/add` and `/sync` take `--ocr MODE` and `--ocr-timeout SECONDS`
in front of the path. In Python, `Lilbee.add`, `Lilbee.sync` and
`Lilbee.rebuild` take the `ocr` and `ocr_timeout` arguments. Each of these
changes one run and leaves the setting as it was. `LILBEE_OCR` sets it for a
process.

When `vision_model` is set, the vision model reads the pages. When it is
empty, Tesseract reads them. There is no Tesseract fallback when the vision
model returns no text for a page. Picking a vision model while `ocr = off`
does not change `ocr`: the pages stay skipped, and lilbee shows a notice.

To use Tesseract while a vision model is set, clear `vision_model`. Every
surface can clear it:

- TUI: pick "(disabled, no model)" in the `vision_model` picker under `/settings`, or run `/set vision_model` with no value or with `none`.
- Environment: set `LILBEE_VISION_MODEL=""`. An empty value clears the vision model for that process. An unset variable leaves the `config.toml` value in place.
- MCP: `lilbee_settings_set({"vision_model": ""})`.
- HTTP: `PUT /api/models/vision` with `{"model": ""}`.

`lilbee status`, the TUI status screen and the OCR rows of `/settings` show one
"Scanned pages" line: read by the vision model, read by Tesseract with its
languages, every page read (`ocr = all`), or skipped (`ocr = off`).

If OCR fails on some pages of a file, lilbee keeps the text it has and
reports the file as partly read on every surface. See
[Manage documents](#manage-documents).

| | Tesseract | Vision model |
|---|---|---|
| **Output** | Plain text | Structured markdown (tables, headings) |
| **Languages** | 100+ via `LILBEE_OCR_LANGUAGE` (e.g. `eng+deu`) | Many scripts (model-dependent) |
| **Retrieval quality** | Fragments lose context | Chunks preserve semantic boundaries |
| **Install** | System package (`brew`/`apt`) | Native GGUF via the built-in mtmd backend, or any vision model reachable via the SDK backend (`pip install --pre 'lilbee[providers]'` / `uv tool install --prerelease=allow 'lilbee[providers]'`) |
| **Best for** | Simple text-only scans | Tables, multi-column layouts, formatted docs |

### Settings for a scanned book

For a scanned book that is mostly running text, use Tesseract. Leave `ocr` at
`auto` and clear `vision_model`.

Leave `extraction_threads` at its default, `0`. A value of `4` measured the
same speed. A value of `8` made OCR extraction slower, because it
oversubscribes the CPU. See what the setting controls under
[Tesseract](#tesseract) below.

On an M1 Pro, with a cold OCR cache, Tesseract indexed a 212-page scanned
strategy guide in about 7.5 minutes, about 2 seconds per page. A second pass
over the same file is faster, because xberg caches OCR results.

A local vision model took 10 to 12 seconds per page on the same machine,
about 35 to 45 minutes for the guide. Its text was not better for search on
running text. Use a vision model for tables, forms and multi-column layouts.

### Which PDF pages get OCR

By default (`ocr_strategy = "auto"`), lilbee OCRs only the PDF pages that have
no usable text. A page has no usable text when its text layer is missing,
garbled, or holds fewer than 32 non-blank characters. xberg decides each page
alone. A page with usable text keeps that text, also when other pages of the
PDF are scans.

On a page that gets OCR, the OCR text replaces the text layer. So a page whose
only text is a page number or a short caption is read with OCR. A page that
has usable text and also an image of text keeps its text, and gains the text
that OCR finds in the image.

Some scans carry a hidden text layer of poor quality, and that layer can pass
the check. To OCR those pages too, set `ocr_strategy` to `scanned_pages`. xberg
then also OCRs every page that it grades as a scan.

`ocr_scan_confidence` sets how sure xberg must be that a page is a scan. It
applies only when `ocr_strategy` is `scanned_pages`. The default is `0.7`. A
slide with a full-page background image grades `0.5`, so lower the value to
`0.5` to OCR such slides.

`force_ocr_pages` overrides automatic page selection. While it is set, only the
listed pages get page OCR in every PDF, and `auto` and `scanned_pages` do not
apply. Pictures on the other pages still give the text that OCR finds in them.
Page numbers start at 1, for example `LILBEE_FORCE_OCR_PAGES=1,3`.

If OCR is off (`ocr = off`), lilbee ignores all three settings.
A change to these settings applies to files that lilbee extracts afterwards.
To apply it to files that are already indexed, run `lilbee rebuild`
(`/rebuild` in the TUI).

### Tesseract

[Tesseract](https://github.com/tesseract-ocr/tesseract) is used automatically
when no vision model is configured. No flags needed.

```bash
brew install tesseract          # macOS
sudo apt install tesseract-ocr  # Ubuntu/Debian
```

By default Tesseract reads English (`eng`). To OCR other languages, set the
language codes; xberg downloads the Tesseract data on first use. Join multiple
languages with `+` (Tesseract's own convention), for example `eng+deu` for
English and German. The setting is the same value everywhere:

```bash
export LILBEE_OCR_LANGUAGE=eng+deu   # environment, this process only
```

```toml
# .lilbee/config.toml -- persisted
ocr_language = "eng+deu"
```

You can also set it in the `/settings` screen in the TUI, or over the HTTP and
MCP settings APIs. Commas work in place of `+` if you prefer (`eng,deu`).

The `extraction_threads` setting controls how much of the machine extraction
uses. It sets the threads for PDF rendering, OCR and layout models. It also sets
how many Tesseract sessions run at once, bounded by free memory. The default
(`0`) uses half the available cores. Restart lilbee for a change to take full
effect.

### Vision models

lilbee runs vision OCR in one of two ways:

1. **Local vision model.** Point `LILBEE_VISION_MODEL` at a GGUF vision model
   (e.g. `lightonocr`) and lilbee serves it on `llama-server` with an `--mmproj`
   projector. This is the recommended path and supports an SSE heartbeat for
   long scans.
2. **Remote vision model.** With `pip install --pre 'lilbee[providers]'` (or
   `uv tool install --prerelease=allow 'lilbee[providers]'`), set the vision
   model to any remote name your SDK backend understands. lilbee will route
   vision calls accordingly.

```bash
lilbee add report.pdf --ocr-timeout 30        # per-page timeout (default: 300s, 0 = no limit)
export LILBEE_VISION_MODEL=lightonocr         # persist across runs (GGUF via mtmd)
```

Pick or change a vision model interactively via `/settings` in the
TUI; the selection is saved to `config.toml` and persists across sessions.
