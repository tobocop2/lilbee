# Changelog

## Unreleased

When a vision model repeats a short line on a scanned page, such as an empty table row, lilbee now stops the reply at the 50th identical line in a row and keeps the text before it. A short line has fewer than 8 characters. Before, the reply ran to the output token limit and the page was lost. Longer lines still stop at the 8th. A page that has 50 identical short lines in a row loses the text from the 50th line on. When lilbee cuts a page, it logs a warning that names the file and the page.

With the default settings, a sync now works out the chunk size once, not twice, for each text, Markdown and PDF file. This saves some lookups on the disk. The time a sync takes does not change.

A restart of a model server no longer happens twice when the old server answers too late. This could happen when the new server got the network port of the old one.

lilbee keeps its own files, such as its data folder and `config.toml`, out of your library. When you add one, it tells you that the file belongs to lilbee.

Only you can change the two system prompts of lilbee now, `rag_system_prompt` and `general_system_prompt`. An agent can read them, and it cannot set or reset them over MCP. You set them in the app, with `lilbee settings set`, in `config.toml` or over the HTTP API.

Agents now have their own key to the lilbee server. It opens the lilbee tools at `/mcp`, the models at `/v1` and the health check, and each other route answers it with 403. Your key, which `lilbee token` prints, opens everything as before. `lilbee launch` and `lilbee agent-config` hand agents their own key, and `lilbee token --agent` prints it. After the update, stop a running server and start it again. Paste a config block that you saved by hand again after that.

While lilbee runs its models and another program holds graphics memory, the Fleet screen now shows the same memory warning that the start of the models logs. Before, the screen showed a smaller shortfall or none.

When lilbee starts its models, and on the Fleet screen while they run, it no longer says "Memory is tight" for a chat model that fits your graphics card at the context window that it starts with. When memory is short, the figure now counts that window.

When a chat model is larger than your graphics cards, lilbee now records for each card no more than the card holds, and shares the record by card size.

When lilbee does not serve a chat model because its context window is too small, the log no longer also says that the model will still load.

Chat is now held for each change that you make in the Fleet tab or in the Fleet drawer over any view. Before, only a change in the drawer over Chat held it, and a question that you sent during another change met a fleet that was being rebuilt. The Fleet screen also refuses a second change while one runs, keeps the `rebuilding fleet…` status until the end, and then shows the new placement.

Sync is much faster with a fast embedder, for example on a GPU. Before, each request to a model read the installed engines from disk several times, which took about half of a sync. 0.6.900rc1 to rc3 have this fault.

A saved chat with an answer that the Markdown reader cannot parse now opens, and shows that answer as plain text. Before, the terminal app closed.

A question about an engine download now stays on top until you answer it. The keys for the sessions and Fleet drawers, the command palette and sync wait for the answer. A chat that you open again during a download that applies the engine to its model no longer asks a second time.

A quit right after you send a message now ends the app cleanly. Before, it could end with a mount error.

On Windows, lilbee now waits when two lilbee processes write a setting or a chat message at the same moment. Before, one of the writes could fail with "Permission denied".

When you open a saved chat whose model needs an engine that is not installed, lilbee now asks to download it, and a pick of that model asks too. This also covers a model whose saved engine you removed: a download of that model from the catalog now asks for the engine first, and it does not download the model if you refuse. Before, lilbee set the model and offered nothing.

With the Python library, a model that you set on a `Lilbee` instance now takes effect at its next call. A change that you make during a sync takes effect when the sync ends. Before, lilbee kept the earlier embedding model loaded, so a rebuild or a sync on that instance ended with an error until you made a new instance.

With `HTTP_PROXY` or `ALL_PROXY` set, chat and embedding requests to Ollama or LM Studio at `localhost` or a loopback address no longer go through the proxy. A server on another computer still uses it.

A search or a question on a library that you cannot write to now works when no engine runs. There, `memory add`, `chat` and `serve` say that the library cannot be written, and `engine stop` still stops the shared engine. Before, these commands ended with a traceback or a permission error.

An error that stops `lilbee` or `lilbee chat` from starting now stays on the screen. Before, the start animation could erase it.

The help of `mcp_sessions_enabled` and the guide now say that all MCP agents share the saved sessions. The guide also says that memory recall over MCP returns facts and no preferences.

A connection to HuggingFace that breaks while lilbee checks a model no longer makes lilbee say that the engine cannot load the model.

The model catalog no longer says `All 0 models loaded` when it lists no model from HuggingFace. When memory is off, `/remember` now names only the command that turns it on in the terminal app.

A model that does not run no longer stays first in a catalog tab that you come back to.

A model that does not run now moves down as soon as the pointer or the focus leaves the cards.

A model that the engine refuses during a download now leaves its place in the open catalog at once.

The model catalog now checks a model again when a check failed for a passing reason, such as a rate limit or no network. It tries a few times over some minutes, and starts again when you leave the catalog and come back.

In the model catalog, the list view now checks the models that it shows, not only the model under the cursor.

On a terminal 80 columns wide, the status line at the bottom is no longer cut in the middle of a word. A long model or task name ends in `…`, and the hint for Tasks shows only when the whole of it fits.

The Flatpak repository moved to https://github.com/tobocop2/flatpak, and the install commands call the remote `tobocop2`. If you installed lilbee with Flatpak, run `flatpak remote-modify --url=https://tobocop2.github.io/flatpak/repo/ lilbee` once. Without it, `flatpak update` finds no new release. Your apps and data stay as they are. If Flatpak does not find the remote, `flatpak remotes --columns=name,url` shows its name beside the old address.

The terminal app now shows the warning about low free memory once for each model. Before, it could show the same warning twice.

Chat no longer stays held after you close the Fleet drawer while Apply or Auto rebuilds the fleet. Before, the chat box stayed disabled with `Reloading the engine · one moment…` after the rebuild ended. A drawer that you open again during the rebuild no longer frees chat early, and a change that fails after you close the drawer now shows its error.

On the Fleet screen, a preview or a load that ends while Apply or Auto still rebuilds the fleet no longer draws over the screen. Before, the rows showed old or previewed values and the `rebuilding fleet…` status went away. A change that fails and cannot read the placement now loads the screen again instead of leaving that status there.

A removal or a wiki build that you stop, for example with Ctrl+C or `kill`, now ends its write before lilbee exits. While another lilbee is writing, a removal that you stop, or a wiki build that you `kill`, gives up its wait at once. Before, the stop could cut a removal, and the next sync brought the removed files back. It could also leave a wiki page half written.

When the disk is full, a command that changes the library now says so, names the folder and tells you what to do. Before, most of them ended with a traceback or a raw storage error.

When the engine fails to load, the terminal app now suggests another model only if another model can help. A wrong `LILBEE_LLAMA_SERVER_PATH` now says how to repair it.

On Python 3.13, a script that uses lilbee as a library no longer crashes at its end when it left an answer of a local engine half read.

A chat no longer stops answering until you start lilbee again. Before, this could happen when lilbee cleaned up an earlier answer that it had not read to its end while a new question was on its way. After that, each question waited without end. 0.6.900rc2 has this fault.

A `usable_vram_fraction` below 0.9 now also holds for a chat model that is larger than the graphics card. The part of the card that the setting excludes stays free, and never less than 1 GiB. Before, such a model filled the card up to the last 1 GiB, whatever you set. Below 0.9, the setting is now a share of the whole card, so memory that another program holds leaves less for the models. At 0.9 and above, nothing changes.

A choice of an engine that cannot load a model is now refused, with the engines that can. Before, lilbee saved it and each search failed. A choice or a preferred engine that you saved before gives way to an engine that loads the model, or the role says why it has none. `lilbee status` shows that reason, and the name on a download is an engine that loads the model.

A SafeTensors, OpenVINO or XDNA model now runs on an installed engine that can load it, whether you picked it or set it in `config.toml`, in the environment or with `--model`. Before, it had no engine until you chose one, and `--model` refused a model that only one engine loads. A pick saves the engine, so a later install does not move a model that you picked. If the engine is your preferred engine, the pick saves nothing and the model follows the preference. If no engine for your computer supports the architecture of the model, lilbee chooses none and says so.

The name of a model from HuggingFace now shows no HTML tag and no image in either of the two kinds of Markdown reader that lilbee checks it with.

A download by repository name no longer installs a vision projector or a DSpark drafter as a model. A repository that holds only such files is now refused. A file of this kind that an earlier version installed stays on your disk until you remove it. An installed projector is no longer offered or accepted as a chat model. A projector beside its own model works as before.

When the embedding model that you set from another server is not available, lilbee now says so. `status`, the health check, the status screen, search, and a sync that has files to read name the model and a step that works, and `lilbee use-embedder` takes a server model. Two spellings of one Ollama model no longer ask for a rebuild.

Setting a model from another server now asks that server, whichever way you set it while lilbee runs. A model that you set together with its API key is saved as you typed it, and a value in the environment or in `config.toml` asks nothing. An agent over MCP and `/set` in the app now refuse a name that a local or added server does not list, and a hosted model whose API key is not set, as the HTTP API already did. A hosted model with a working key, and a model from a server that you added, no longer count as missing.

Setting a model from Ollama, LM Studio or a hosted service now works when you type its name in another letter case, or with a space for a dash, and only one such name is listed. lilbee saves the name as it is listed, and setting the name that is already saved changes nothing. If your library was built under the old spelling and you switch to the listed one, lilbee asks for a rebuild.

A model download that fails before it starts now says why: no connection, downloads switched off, the HTTP status that HuggingFace gave, or a proxy or sign-in page that changes its answers. Before, it mostly said that the file did not exist.

When you add a folder that holds your lilbee library, lilbee now leaves its own files out of the index: the data folder, the engine folders, the `logs` and `shards` folders, `config.toml`, `state.toml` and `sync.turn.owner.json`. The letter case in which you typed their paths does not matter. Files of these that an earlier version indexed stay in the index. To take them out, run `lilbee rebuild`, or `lilbee remove` with their names.

When an agent calls `ask` over MCP, the answer uses the memories of that agent and the ones you marked shared, and a memory that lilbee saves from it belongs to the agent.

An agent that gives no agent id can use the memory tools again. Before, `memory_remember`, `memory_recall`, `memory_list` and `memory_forget` ended with an error over MCP unless you set `LILBEE_AGENT_ID` or the agent sent `agent_id`. lilbee now files those memories under the name of the MCP client.

Agents whose names differ in a sign, an accent or a letter of another alphabet no longer share new memories. Names made of words of English letters and digits still share them when they differ only in upper and lower case, or in the space, dot, hyphen or underscore between two words. Agents that give no name now have one set of memories together. They keep it between requests, and each of them can read and delete all of it. Each agent still finds its memories from an earlier version, and so does every other agent that shared them before. When an agent updates such a memory, lilbee stores the new one and keeps the old one too. To delete the old one, use `memory_forget`.

SafeTensors text models now start as chat models on mistral.rs. Before, most of them failed with `max_model_len=... is not supported by this model loader`, on a CPU and on a GPU. Models that load only as multimodal, such as Gemma 3, Gemma 4, Qwen VL or Llava, no longer fail with `Unsupported Hugging Face Transformers -CausalLM model class`, because the engine now picks their loader. lilbee now passes the context window only to a loader that takes it. It also reads the window from the `config.json` of the model, so a model with a small window is no longer planned with a larger one.

The lists of memories are now complete. A memory that an agent stored as shared goes into your prompt, but `/memories`, `lilbee memory list` and `/api/memories` did not show it. They now show each one with the name of the agent, and you can delete it there. `lilbee memory list` also shows the whole id of each memory, which `lilbee memory remove` needs. In the HTTP API, each row of `/api/memories` now has an `owner` field, and `PATCH /api/memories/{id}` answers 409 when you try to change the sharing of a memory of an agent.

A memory that you or an agent changes is no longer lost when lilbee cannot store the change, for example on a full disk, or stops at that moment. Before, lilbee deleted the old memory first.

When you press Enter on a model in the model picker, lilbee uses the model and does not ask which engine runs it. To change the engine, press `e` or `ctrl+l` on the model. The checkbox for that question is gone from the Engines tab, and an old `choose_engine_on_pick` line in `config.toml` gives a warning and is ignored. The picker rows now say `(default)` or `(your pick)` after the engine, and the engine picker says `default` where it said `auto`.

When a model waits for its engine to download, a newer model that you picked for the same role stays, also after `/model` or the command palette. A second pick that you decline or that fails leaves the first one to apply.

The screen answers keys much sooner while a long chat answer is drawn. A very long answer or a very large table can still stall it for a few seconds.

A long answer that arrives piece by piece now finishes drawing much sooner after the model ends.

A chat answer, a wiki page or a model description with very many bare addresses in one paragraph no longer slows the screen. In such a paragraph, addresses written without link syntax show as plain text and are not clickable. Links written as `[label](address)` and addresses in other paragraphs stay links.

In the model catalog, `fits` and `tight` now mean that lilbee loads the model on your computer. Before, lilbee worked this out from an estimated size, and a model that said `fits` could then fail to load. A model that does not run here goes behind the others, and its details give the reason in place of a number of GB. A model that lilbee did not check yet says `not checked`, and lilbee checks it when you move to it. The terminal app asks before it downloads a model that does not run here. The command line, HTTP and MCP download it and give a warning.

On Windows, the model catalog now also says whether a model that you did not install runs on your computer.

Over HTTP and MCP, each row of the catalog has a `fit` with the answer that lilbee already has: `fits`, `tight` or `wont_run`. A `fit` of `null` means that the model was not checked yet, and `max_fit` keeps such a model.

lilbee now asks the engine whether it can load each model that the catalog offers first. It reads only the start of the file for this. When the engine refuses one, for example because a part of the file is missing, the terminal app shows the next model in its place. A pull of the refused model stops before the download and says why, from the terminal app, the command line, HTTP and MCP.

When Hugging Face answers a read of a model file with an error, or does not answer, lilbee no longer says that the engine cannot load the model.

A download by repository name no longer takes a drafter, the small file that only speeds up another model, in place of the model. lilbee reads this from the file itself, not from its name. A repository that holds only drafters is now refused with the reason.

The first chat screen of the terminal app now lists the steps that are still open: pick a model, pick an embedding model, add a folder and ask a question.

Slash commands such as `/add` now work in the chat before you pick a chat model.

The model catalog no longer counts the models of engines that you did not install: one line says that more engines run more models, and a click on it opens the engines.

An agent can no longer change a setting that names a folder, a program or an address over MCP: `documents_dir`, `vault_base`, `linked_roots`, `llama_server_path`, `crawl_browser_extra_args`, `crawl_login_host`, `ollama_base_url`, `lm_studio_base_url` and `release_check_url`. You change them in the terminal app, with `lilbee settings set` or in `config.toml`. `lilbee add` and `lilbee remove` still maintain `linked_roots`, and the HTTP API no longer changes it.

When an agent opens a folder with `lilbee_init`, its session no longer takes these settings from the `config.toml` in the folder's `.lilbee`, neither at once nor when the file changes later. The session keeps its values, the other settings of that file apply, and the answer names the ignored ones in `warning`. If you start lilbee on the folder yourself, all its settings apply as before.

After `lilbee_init`, an agent's session now keeps its exports, settings, profiles and wiki pages in the `.lilbee` folder of the project, as a server that you start in the project does. Before, they went to the project folder itself. Files that an earlier session left there stay there: move the ones that you want to keep into `.lilbee`.

The HTTP API no longer changes `llama_server_path` and `crawl_browser_extra_args`, so the Obsidian plugin no longer shows them. Set them on the computer that runs lilbee, in the terminal app, with `lilbee settings set` or in `config.toml`.

`Lilbee.close()` during a sync now stops the sync, which raises `lilbee.InstanceClosedError`, and waits for it to end. A closed instance refuses to sync. Before, the sync went on with a released engine and failed its files.

In the Python library, each `Lilbee` instance now reads scanned pages with its own `vision_model`. Before, it used the vision model of the process and the engine that lilbee set up last, and failed each scan when the process had no vision model.

A file that lilbee cannot split into chunks now shows as failed, with the reason. Before, with semantic chunking on, a slow or stopped embedding model made lilbee report the file as one with no text and leave it out. Semantic chunking no longer stops at a time limit of its own; each request to the embedding model still has one.

A request that waits for a model to load now ends when you stop lilbee or close your program. When `lilbee serve` or `lilbee mcp` stops, each waiting request gets a short message that the server is stopping, and not an error about a closed connection. A search whose client leaves no longer keeps working, and a stopped `lilbee mcp` sends the reply of a call in work before it ends.

A setting that changes while a Settings tab is still opening no longer closes lilbee. Before, if a setting changed in that moment, lilbee could stop with an error, or a row could keep the old value.

A stop signal, such as `kill` or a closed terminal, now always ends a lilbee command. Before, a signal that arrived at a bad moment could leave the command running for ever, or end it with the wrong exit status. If `lilbee sync`, `lilbee add` or `lilbee rebuild` is writing a batch of files to your library when the signal arrives, that write ends first. A second signal still ends lilbee at once.

When `lilbee serve` stops while the library is still opening, it now ends a write in work before it exits, and waits 60 s for it at most.

`lilbee serve` no longer cuts a library write at its 60 s exit deadline. It waits up to 60 s more for the write.

The MCP server no longer cuts a library write when the program that started it ends. It waits up to 60 s for the write.

A sync or an add that you stop no longer prints a traceback. If the stop leaves entity rows unwritten, one line says so and tells you to run `lilbee rebuild`.

A removal over HTTP that a stop of the server interrupts now answers with what it removed. Before, it answered with error 500.

If you change the embedding model while lilbee adds, imports or rebuilds, the running work now keeps the settings it started with. Before, lilbee could store entries of the old model under the name of the new one, and a search then ranked those entries badly or did not find them. If the engine already serves the new model, the running work stores nothing more: an import or a new memory ends with a message, a sync or a rebuild names the files that it did not add, and you start the work again. If you changed the embedding model during an add, an import or a rebuild in an earlier version, run `lilbee rebuild` once to repair the library.

A chat request that you cancel while lilbee connects to the engine now always stops. Before, the cancel could get lost in that moment, and the request went on until the engine answered.

The context chip under the chat no longer keeps an old number when a slower, earlier count finishes after a newer one.

In the model catalog, lilbee no longer moves the focus from the tab strip back to the cards when you reach the strip right after you open a tab.

In the model catalog, lilbee keeps the focus on the control you are on when the list of models arrives. Before, it moved the focus to the first card.

The Search switch under the chat no longer takes an older answer about your embedding model after a newer one.

The Engines tab in Settings no longer goes back to an older list when a slow read ends after a newer one.

lilbee now reaches its own engines when your computer has a proxy set. Before, with `http_proxy` set and no `no_proxy` entry for your computer, lilbee sent requests for its own engines to the proxy, so `lilbee add` and `lilbee ask` could wait without end, and `lilbee launch` did not find a running `lilbee serve`. Those requests now stay on your computer. Downloads from Hugging Face use the proxy as before.

With a proxy set, lilbee also skips it when it lists the models or reads the model details of Ollama or LM Studio on your computer, and an agent that `lilbee launch` starts reaches lilbee. "On your computer" means a server address with `localhost`, a `127.x.x.x` address, `[::1]` or `0.0.0.0`. A server at any other address, which includes the name or network address of your computer, still goes through the proxy. Chat and embedding requests to Ollama or LM Studio, and reranking requests to LM Studio, still use the proxy settings at every address, so add the host of your server address to `no_proxy` for those, such as `localhost`, `127.0.0.1`, `0.0.0.0` or `::1` without brackets.

Model details no longer say that a model of Ollama, LM Studio or a hosted provider is installed when lilbee does not know it. A model that the server does not list shows as not installed. When the server cannot be asked, or the provider has no API key, `lilbee model show` prints `unknown` and JSON holds `null`.

The lilbee server now takes the name of an Ollama model in any letter case, as Ollama does, when a client sends a chat or sets a model. `ollama/qwen3` with no tag means `ollama/qwen3:latest`. A model that you set must be on the server that its name gives: `ollama/NAME` no longer matches a model that only LM Studio holds. The list of models shows a name once for each server that holds it. LM Studio names must still match the listed name exactly.

Removing a vision model while another model of the same repository downloads now keeps the shared projector file, which the download needs.

A `HF_ENDPOINT` that is empty or not a web address, and a Hugging Face timeout below zero or too large, now give a message that names the setting.

When `HF_ENDPOINT` holds a login with no host, such as `http://name:password`, lilbee no longer prints the password in its message, unless the password is a number that can be a port.

Removing a model by its repository name alone, such as `lilbee model rm org/model-GGUF`, now removes the installed model of that repository, in any format. Before, it removed nothing. With several installed models, lilbee removes none and names them. With `#gguf` after the name, only the GGUF models count.

When you pull a file that is not a full model, such as a draft head or a vision projector, lilbee still fetches the full model of that repository, and now says which file it fetches and why.

In the model catalog you can now find a model's details. Point at a card or a row and an `ⓘ` shows at the end of its first line: click it, or press `i`. The bar at the bottom names the key. The window now also shows the description that the model's publisher wrote on HuggingFace, without images, HTML tags or hidden characters, and says why when there is none to show. A model's short summary can no longer change your terminal title or clipboard when you open the details. Everything the window shows now also comes from the `model_show` tool, `POST /api/models/show` and `lilbee model show`, for models that are not installed too.

You can now add files with the first recommended embedding model, `embeddinggemma-2`. Before, each file failed with "Embedding dimension mismatch: expected 512, got 768", because lilbee read the inner size of the model and not the length of its vectors. A file that failed before the update stays out of the index until you run `lilbee sync --retry-skipped` or add it again. A library that already works is not rebuilt. In Python, a `Lilbee` instance now takes the vector length from its embedding model, in place of `embedding_dim`. It keeps `embedding_dim` when you pass a provider of your own. If `gguf-parser` is not installed yet, the first run of your program also keeps `embedding_dim`: an add then fails when the model has another vector length, and works when you start the program again.

lilbee no longer gives up on an engine that only loads slowly. Before, an embedding model that needed more than two minutes to load, for example on a slow processor, failed the sync and told you to set a smaller `chunk_size`. Now lilbee waits while the engine uses the processor, reads its files or grows in memory, for up to one hour, and `lilbee sync`, `lilbee ask`, `lilbee search` and the terminal app say that a model is still loading. An engine that stops making progress is still stopped after the same wait as before, and the error says so.

When you stop an answer, lilbee now stops that answer only. Before, a stop in the chat screen also ended the other answers that the same engine was writing. A stop now takes effect within a second in every step of a turn, also while lilbee reads your question, condenses the history or waits for a model to load. When a program closes its connection to `/api/ask`, `/api/chat`, `/v1/chat/completions` or `/v1/messages`, the engine stops writing that answer. A stop also ends a turn with a remote model at once. If that model streams its answer and has not sent its first word, its server can go on with the request until it does.

The error texts that lilbee sends over HTTP and MCP are now shorter, and the reason is in the server log.

When a program opens several lilbee instances and one of them closes or reloads while another starts, the start still checks that its models fit in the free memory. Before, the check was skipped or used other figures, and a model that did not fit could load.

lilbee now uses gguf-parser [v0.32.1](https://github.com/gpustack/gguf-parser-go/releases/tag/v0.32.1).

`lilbee engine install lemonade` now installs Lemonade from a lilbee pack, on Linux x86_64 and Windows x86_64.

lilbee now downloads llama-swap and gguf-parser from their upstream releases, at pinned versions with a checked digest, and no longer builds them from source. `lilbee engine install` gets both, and each one also downloads on first use. With only your own `llama-server` installed, you no longer need `go install` for either tool. A `llama-swap` or `gguf-parser` on `PATH` is still used, and the log now names the pinned version that it replaces. lilbee no longer runs the copies inside an installed llama.cpp pack. To install the two tools with no network, copy their release files into the `packs` folder.

The ROCm build now uses ROCm 7.2.4.

On Linux, `lilbee add` and `lilbee sync` no longer print a `RuntimeWarning` about fork support. lilbee now starts the engine programs without running its own code in a copy of itself first, which also removes a small chance of a hang. On Linux, an engine program that stops with lilbee is now watched by a small `/bin/sh` process, as on macOS.

An engine now changes version only when you update lilbee. After an update, lilbee keeps your installed engine until you run `lilbee engine install ENGINE`, and the engine list, the Engines tab and an engine start name that command.

The llama.cpp engine pack is now built from lilbee's llama.cpp fork, based on b13614, on every platform. The engine reports its memory use, so lilbee no longer reads it from the server log. It also knows the tokenizer of Inkling 2 models such as Muse-Glimmer, which the older pack refused with `unknown pre-tokenizer inkling2`. On Windows, the engine pack has fewer processor variants: a Cooper Lake, Ivy Bridge, Piledriver, Sapphire Rapids or Zen 4 processor now uses a more general one. On macOS, the engine pack no longer uses Apple's Accelerate library for work on the processor, and its download is larger, about 50 MB.

A reasoning model now stops thinking in time to answer. The limit is the room left in the context, and on a streamed turn also 900 seconds, under a ceiling of 64,000 tokens. llama.cpp ends the thinking and answers in the same generation. The setting `max_reasoning_chars` is gone. In its place are `max_reasoning_tokens` (blank by default) and `max_reasoning_seconds` (900 by default). An old `max_reasoning_chars` value in `config.toml` or the environment has no effect. A `thinking.budget_tokens` value on `/v1/messages` is now the limit for that call. With thinking off, lilbee now passes no reasoning on: llama.cpp gets a budget of 0, and a model that reasons anyway elsewhere is stopped and asked again. The second request has a limit too, and lilbee does not ask a third time. If that request is not streamed and gives no answer, or if it is streamed and passes its limit before it answers, the turn ends with an error that tells you to use another model. If the token ceiling or `max_reasoning_tokens` stopped the first request, the error also names `max_reasoning_tokens`. lilbee's own internal calls treat a missing answer as an empty reply.

The model catalog no longer lists a Hugging Face model twice when a search and a page of results load at the same time.

lilbee now works with version 2 of tree-sitter-language-pack, which splits source code into chunks. Version 2 checks each downloaded parser against a digest before it loads it. It also takes longer on each code file, because it loads the parser again for each one. Version 2.1 and later have no wheel for Intel Macs or for Linux with a glibc older than 2.38, such as Debian 12 or Ubuntu 22.04. There, `pip` builds it from source and needs a C compiler.

The standalone builds move from version 1.12.5 of that package to 2.2.0. About 100 more file extensions now count as code, `.log` and `.env` among them, so a sync can index log files and environment files such as `prod.env`, with the secrets in them. Check what your documents folder holds. Many code files also split into different chunks. A file that did not change keeps its old chunks until you run `lilbee rebuild`.

Remote providers now run on liter-llm 3. A Bedrock reply that the context window cuts off now reads as cut off. Gemini and Vertex AI replies blocked by Model Armor, or for a prohibited or recited image, now read as blocked. The list of hosted models comes from liter-llm, so it changes too: some models leave it (`gpt-4` and `gpt-5` at OpenAI among them) and new ones appear.

In the model catalog, a tab that you pick with a number key, `<` or `>` now stays open. Before, if you pressed the key just as the previous tab finished loading, the catalog switched straight back to that tab.

In the model catalog, a key that you press right after you open the Library tab or another model tab now keeps its effect. Before, the cursor could jump back to the first card or row. The same applies to a key that you press right after you sort the list view.

In the list view of the model catalog and in the model picker, Enter now acts on the model that is under the cursor when you press it. Before, if the list changed right after the key, lilbee could download or use the model that took its place.

An installed model now stays in the model catalog when the Hugging Face Hub refuses a request or cannot be reached. This applies to the Chat and Library tabs, `GET /api/models/catalog` and the `catalog_browse` MCP tool. When the Hub answers, the row shows the Hub data. Where the Hub gives no size or parameter count, the row shows the figure of the installed copy.

lilbee now ignores letter case in the repo id of a Hugging Face model, as the Hub does. If you installed `Qwen/Qwen3-0.6B-GGUF`, then `qwen/qwen3-0.6b-gguf` names the same model when you select, show, pull or remove it. The file name and the format must still match exactly. In `GET /api/models` and `GET /api/models/catalog`, `installed` is now true for a model that you installed under another letter case of its repo id.

In the model catalog, a tab switch with a number key now puts the cursor on the first model of the new tab, so the delete and download keys work at once. In the list view, the cursor keys step over section headings, and a background refresh keeps the cursor.

One `lilbee serve` now answers chat requests for any installed chat model. When `POST /v1/chat/completions` or `POST /v1/messages` names an installed chat model that is not the one in use, the server unloads the current model and loads the named one. A request for that model waits for the switch. A stream that runs on the old model ends whole before the switch starts. The switch does not change `config.toml`, so a restart serves the configured model again. A request that names no model gets the model in use, and `/v1/models` lists that model first. If the named model does not fit in memory or does not load, the server keeps the previous model and answers with an error that names the model and the reason. A request that names an installed model that is not a chat model, such as an embedding model, gets a 400 that says so. `POST /v1/messages/count_tokens` does not switch the model: a count that names another installed chat model gets a 400, as before.

`lilbee acp` is new. It runs lilbee as an agent for editors that speak the Agent Client Protocol. The editor starts the command and chats with your library over stdio. Answers stream as they are written, each cited source arrives as a link to its file, and a saved session can be loaded again from the editor. The agent reads text prompts only and refuses an attachment with an error that names it.

You can now set the OCR mode and the OCR timeout for one run from the Python API and from the chat. `Lilbee.add`, `Lilbee.sync` and `Lilbee.rebuild` take `ocr` and `ocr_timeout`. The chat has a new `/sync` command, and `/add` and `/sync` take `--ocr MODE` and `--ocr-timeout SECONDS`. A mode or timeout that is not valid is refused with an error that names it. The run does not change the setting. `/add` refuses the options for a URL, because OCR does not apply to a crawled page.

A REST client can now cancel an add. Give `POST /api/add` or `POST /api/add/upload` an `add_id`, then send `POST /api/add/cancel` with that id. As with Ctrl+C on `lilbee add`, the cancel removes what the add did not finish: a source with no file indexed is no longer added, and an uploaded file that the server did not index is deleted. The stream of the add ends with a `done` event that carries `cancelled` and `not_added`. A stream that only closes still keeps every source.

`DELETE /api/models/{model}` now removes a model whose ref holds slashes, such as `org/repo/model.gguf`. Before, the route matched one path segment, so the server answered with an error for these refs and a REST client could not remove the model.

When an engine has a second build on disk that is not the build its pin names, `lilbee engine list`, the `/engine list` command and the Engines tab in Settings now mark that build as "differs from the pin". lilbee runs only the pin build, and Remove stays on the row of the other build. Each build in the `builds` field of `GET /api/engines` and the `engine_list` MCP tool has a new field, `differs_from_pin`.

A chat, vision or LLM reranker model now starts with a bounded prompt cache and at most 4 context checkpoints a slot. Before, the engine could keep up to 8 GiB of idle prompts and 32 checkpoints a slot in system memory, which the plan did not count, and a small machine could swap. The cache is half the system memory that the plan leaves free, at most 8 GiB. An embedding model and a cross-encoder reranker keep no prompt cache. If the plan leaves no room, the model still loads without a prompt cache, and lilbee logs one warning. If the plan leaves no room for a checkpoint, lilbee logs one warning that each turn reprocesses the whole conversation, also when the prompt cache stays.

`lilbee placement show`, `lilbee placement preview` and `GET /api/placement` now show how much memory the planner charges for each role. The figure is for one instance of the role. It is card memory for a GPU role and system memory for a CPU role. The API field is `charge_bytes`, and it is `null` when the planner has no charge for the role.

The `[engine]` extra is gone. `pip install lilbee[engine]` no longer installs an engine. Run `pip install --pre lilbee`, then run `lilbee engine install` to get the llama.cpp engine pack. If you skip the command, lilbee installs the pack the first time a model needs it.

If you installed the old extra, the `lilbee-engine-llama-cpp` wheel stays in your environment. The wheel takes precedence over the pack. To use the pack, run `pip uninstall lilbee-engine-llama-cpp`, then run `lilbee engine install`.

The llama.cpp packs cover Linux on x86_64 (CPU, CUDA, ROCm, Vulkan and OpenVINO), Windows on x86_64 (CPU, CUDA and Vulkan) and Apple silicon (Metal). lilbee picks CUDA for a usable NVIDIA driver, ROCm for a supported AMD card on Linux, Vulkan for other AMD and Intel graphics, and CPU for the rest. No pack exists for Linux on ARM, Windows on ARM, or Intel Macs. On those computers, use a bundled build. Or set `LILBEE_LLAMA_SERVER_PATH` to your own `llama-server`.

On a computer with AMD or Intel graphics that no pack can use, for example with no Vulkan loader, lilbee installs the CPU pack and logs a warning that names the GPU vendor.

When every file fails to ingest because the model engine failed, `lilbee ask` now says that nothing is indexed and names the engine error, not "Your library is empty". The library records each such file with a new held state, `retry`, and the next sync tries the file again. An older lilbee cannot read a library that holds a `retry` record. To go back to an older lilbee, run `lilbee sync` with a working engine first, or run `lilbee reset`.

The Linux executable now starts its local engine on a computer that has no `libgomp`. Before, the engine of the CPU, Vulkan and CUDA builds failed at start with `error while loading shared libraries: libgomp.so.1`, and no local model ran. The engine now builds without OpenMP on Linux. CPU speed changes little. In a test with a 0.6B and a 1.7B model on a quiet 32-core machine, prompt processing was 0% to 5% slower, and token generation stayed within the noise of the test. The build now also stops when a bundled file needs a library that the bundle does not carry and a base Linux system does not provide.

A POST route now answers 201 only when it adds one item and returns its id. The routes that add a memory, a session, a forked session or a preset keep 201. Twenty other POST routes answered 201 by default and now answer 200: the streams (`/api/add`, `/api/add/upload`, `/api/ask/stream`, `/api/chat/stream`, `/api/crawl`, `/api/import`, `/api/models/pull`, `/api/sync`, `/setup/crawler`, `/api/wiki/generate/{slug}` and `/api/wiki/synthesize`), the queries and actions (`/api/ask`, `/api/chat`, `/api/models/show`, `/api/documents/remove`, `/api/sessions/{id}/claim`), and the wiki routes `accept`, `index`, `lint` and `prune`. A client that tests for success with `res.ok` needs no change. The response bodies are the same.

A session id now names a saved session only. A very long id gets the answer for an unknown session. Before, it gave a server error.

Over MCP, a dataset export now takes a new file name, and the file goes to the `exports` folder of the data folder. The result holds the full path. The `lilbee export` command and `/export` still write to any path.

The `.gitignore` in a project's `.lilbee` folder now leaves out `exports/` too, so git no longer lists the text of your documents. An existing `.gitignore` that you did not change gets the new line at the next `lilbee init`, `lilbee_init` or export over MCP. One that you changed stays as it is. A read-only one also stays, with a warning in the log.

When lilbee cannot write to the library, because its folder is read-only or its lock file cannot be made or opened, `remove`, `add`, `sync`, `rebuild`, `memory add` and `wiki wipe` now say so in one plain error. So do their MCP tools and HTTP routes, and `/delete` and `/remember` in the terminal app. Over HTTP the status is 409. `add`, `sync` and `rebuild` stream their progress, so they send the error as an event instead. The text that an MCP or HTTP client gets names no folder of the server. A wiki wipe also checks for a full disk before it deletes a page, so a refused wipe keeps your pages.

In the standalone executable, `lilbee export` now writes the parquet or JSONL file. Before, it stopped with an error about a missing `pyarrow.acero` module, and so did `/export` and the export over HTTP and MCP.

When an export fails on Windows, the error now shows the path as you write it. Before, each backslash in it was doubled.

The engines that lilbee starts on your computer now ask for a key. lilbee makes a new key each time it starts them and sends it by itself, so you set nothing. mistral.rs and the model server that Lemonade starts do not ask for the key.

After you open a library with this version, lilbee 0.6.90 can still add files to it. Before, each file that 0.6.90 added failed. A library that a release candidate changed is repaired when this version opens it, and no file is read again. When such a library is in a read-only folder or on a full disk, it opens for reading, and the next write or open that can write repairs it. A new chat from an editor no longer stops `lilbee sessions list` in 0.6.90.

On Windows, `scoop install lilbee-rc` now installs the newest release candidate as the command `lilbee-rc`, beside a stable `lilbee`.

## 0.6.66b481

You can now keep the HTTP server running in the background under your OS launcher: `brew services start lilbee` on macOS, `systemctl --user enable --now lilbee` on Arch, or import `nixosModules.lilbee` on NixOS. All three pin the server to `127.0.0.1:42697`. The daemon helps clients that hit the HTTP REST API (the Obsidian plugin, custom GUIs, scripts). The TUI, `lilbee chat`, the MCP server, and the rest of the CLI cold-start by design and are unaffected.

## Module reorganization

Module reorganization: top-level layout grouped under core/, data/, retrieval/, catalog/, modelhub/, runtime/. External users importing from old `lilbee.X` paths must update to the new package paths. No behavior change.
