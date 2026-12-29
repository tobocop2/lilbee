# Install, list and remove engine builds

An engine build is one installed copy of an engine: its name, its version and its
backend. lilbee keeps engine builds in the engines folder, beside the models folder.
See [the engine table](README.md) for the engines.

## Every surface

| Action | CLI | Chat command | REST | MCP tool |
|---|---|---|---|---|
| List the builds | `lilbee engine list` | `/engine list` | `GET /api/engines` | `engine_list` |
| Install an engine | `lilbee engine install ENGINE` | `/engine install ENGINE` | `POST /api/engines/install` | `engine_install` |
| Remove a build | `lilbee engine remove ENGINE VERSION BACKEND` | `/engine remove ENGINE VERSION BACKEND` | `DELETE /api/engines/{engine}/{version}/{backend}` | `engine_remove` |

The body of `POST /api/engines/install` holds `engine`. The REST route and the MCP
tool take only an engine name. They do not take a pack file.

`GET /api/engines/rows` answers the rows of the engine table in the TUI settings, as
`{"rows": [...]}`. The route has no CLI, chat command or MCP tool. Each row holds `engine`,
`state`, `version`, `backend`, `download_bytes`, `size_bytes` and `roles`. `state` is
`installed`, `bundled`, `user_installed`, `not_installed` or `differs_from_pin`.
`download_bytes` is set only for an engine with no build and a pack for this computer.
`size_bytes` is the size of a build on disk. `roles` names the roles that use the engine.
`GET /api/engines` keeps its own shape, which is the same on the CLI, REST and MCP. The
rows route needs no setting.

`GET /api/engines`, `lilbee --json engine list` and the
`engine_list` tool add `server_build`: the llama-server that runs, its source, its
build, the pinned build, a `state` (`older`, `current`, `newer` or `unknown`) and the
`remedy` for an older one. It is null when there is no llama-server.

On the HTTP server, the install and the removal need the setting
`allow_http_engines`. The MCP engine tools need the setting `mcp_engines_enabled`.
See [Choose the engine of a model](choose.md#every-surface).

## List the builds

Run `lilbee engine list` to see the engine builds installed beside the models.
If none is installed, it prints `No engine builds are installed.` The command
and `lilbee engine install` print the line `Engines folder:` with its path. The
`/engine list` chat command ends with the same line.

The list shows only the engines that this computer can run. It prints one line
`<engine> not installed` for each of those engines with no installed build.

With `--json`, the CLI, the MCP tool and the REST route return the same five fields:

- `builds`: the installed builds.
- `damaged`: each engine folder that lilbee cannot use, as its `folder` and an `error`.
- `not_installed`: the engines with no installed build.
- `experimental`: each engine with devices that have no record, and those devices.
- `engines_folder`: the path that the `Engines folder:` line shows.

Each build in `builds` has a `not_run_on` field with the devices of its own cell.
It also has a `differs_from_pin` field. The field is `true` for a build that is not the build the pin names for this computer. A build that differs stays on disk and runs nothing. If the pin build of the engine is installed too, `engine list` ends the line of the other build with `, differs from the pin`. If the pin build is missing, see below. The Engines tab shows the same words, and keeps Remove on that row.

A llama.cpp pack of the pin version and backend with another checksum is the one exception. If lilbee runs its `llama-server` from that pack, the pack keeps serving until you install the listed pack, and `engine list` prints the command `lilbee engine install llama.cpp`. If `LILBEE_LLAMA_SERVER_PATH` is set or lilbee has a bundled engine wheel, that pack does not serve and `engine list` does not mark it.

If lilbee has no record of an engine on a device, the engine is experimental
there and the line ends with `, experimental: not run on <device>`. The list then
prints a note that says what experimental means and where to report a result.
The install output prints the same words.

If the build of an engine differs from the pin, `engine list` prints one line:
the engine is not installed, and the line names the build that differs.

## The engines folder

Every data directory shares the engines folder, so `LILBEE_DATA` does not move it.
To move it, set `LILBEE_MODELS_DIR`. That variable also moves the models folder and
the Hugging Face cache. `LILBEE_ENGINE_DIR` moves the machine engine slot. To
isolate a run fully, follow the steps in [What the data directory
holds](../usage.md#what-the-data-directory-holds).

## Install an engine

```bash
lilbee engine install <engine>
```

With no engine name, the command installs `llama.cpp`. The install checks that this
computer can run the engine, then checks the digest and the licence of the pack. If
the computer fails the check, the command names the feature it lacks and installs
nothing.

Only the llama.cpp pack installs on first use, when a model needs it. Every other
engine needs this command.

An engine that is not bundled needs a pack. These packs are published:

| Engine | Packs |
|---|---|
| `llama.cpp` | Linux x86_64 (CPU, CUDA, ROCm, Vulkan, OpenVINO), Windows x86_64 (CPU, CUDA, Vulkan), macOS 14 on Apple Silicon (Metal) |
| `ik_llama.cpp` | Linux x86_64 (CPU, CUDA) |
| `mistral.rs` | Linux x86_64 (CPU, CUDA on Ampere to Blackwell cards), Windows x86_64 (CPU), macOS 15 on Apple Silicon (Metal) |
| `tei` | Linux x86_64 (CPU, and CUDA for each card generation from compute capability 7.5), macOS 14 on Apple Silicon (Metal) |
| `mlx` | macOS 14 on Apple Silicon (Metal) |
| `ovms` | Linux x86_64 and Windows x86_64 (OpenVINO: CPU, Intel GPU, Intel NPU) |
| `lemonade` | Linux x86_64 and Windows x86_64 (AMD XDNA2 NPU) |

The `openvino` engine installs the OpenVINO pack of llama.cpp. Its Intel NPU target is experimental, not verified on NPU hardware.

A computer with no pack for its platform gets the no-pack text. Nothing is
installed, and llama.cpp stays in use.

lilbee builds no engine for Windows on ARM64 or Linux on ARM64. On these computers,
use a model server on another computer or a hosted provider, or set
`LILBEE_LLAMA_SERVER_PATH` to a `llama-server` that you build. The install and the
launch errors say the same.

On Linux, the install reads the libraries of the server program and names each one that
the computer does not have. On an Arch system it also names the package that holds each
library that lilbee knows.

The install needs room for the unpacked files. If the volume has too little, lilbee
unpacks nothing and says how much it needs.

If the install refuses an engine it knows, for example because no pack of the
engine is published, the REST route answers 422 with the code
`engine_install_refused`. The MCP tool returns the same `code`, and
`lilbee --json engine install` prints it. An unknown engine name has no code.

The JSON answer of `lilbee --json engine install`, the REST route and the MCP tool
carry `engines_folder`, the same field as the list.

During the download, the command line shows a progress bar on stderr, and the
chat screen shows the bytes in the task bar. Each failed attempt prints its
cause and its number. The MCP tool and `POST /api/engines/install` return one result
at the end and show no progress.

### Install with progress over REST

`POST /api/engines/install/stream` takes the body of `POST /api/engines/install` and answers
with server-sent events. It needs `allow_http_engines`. The events are:

| Event | Data |
|---|---|
| `progress` | `percent` and `detail` |
| `retry` | `message`, the cause and number of a failed attempt |
| `done` | the fields of the blocking route, or `{"cancelled": true}` after a cancel |
| `error` | `message`, and `code` set to `engine_install_refused` for a refusal |

A refusal arrives as an `error` event, because the install runs after the stream opens. The
route answers 409 while an install of the same engine runs. Other engines install in parallel.
A client that closes the stream stops the download. The engine stays reserved until the
download ends. The engine routes answer 200. The pull and add streams answer 200.

`POST /api/engines/install/cancel` takes `{"engine": "ENGINE"}`, stops the install of that
engine and answers `{"engine": "ENGINE", "cancelling": true}`. The stream then ends with
`done` and `cancelled`. A cancel that lands after the build is installed ends with `done`
and a note: the build stays, and the router that starts it is missing. The route answers 404 when no install of the engine runs. It needs
`allow_http_engines`.

### How each llama.cpp pack reports memory

After a launch, lilbee compares the memory that the engine used with its own
estimate. An engine that serves `GET /memory` answers this directly. Upstream
llama.cpp has no `GET /memory` (upstream pull request 26130 is open). Every
llama.cpp pack is built from the source that lilbee pins, a fork that has
`GET /memory`, so every pack serves it. A `llama-server` that does not serve
`GET /memory`, such as an upstream build, is read from its startup log.

<!-- readback-cells:start -->
| Pack cell | Memory readback |
|---|---|
| `windows-x86_64-cpu` | `GET /memory` |
| `windows-x86_64-cuda` | `GET /memory` |
| `macos-arm64-metal` | `GET /memory` |
| `linux-x86_64-cuda` | `GET /memory` |
| `linux-x86_64-cpu` | `GET /memory` |
| `windows-x86_64-vulkan` | `GET /memory` |
| `linux-x86_64-vulkan` | `GET /memory` |
| `linux-x86_64-rocm` | `GET /memory` |
| `linux-x86_64-openvino` | `GET /memory` |
<!-- readback-cells:end -->

### A llama-server that you supply

lilbee looks for `llama-server` in this order: the path in
`LILBEE_LLAMA_SERVER_PATH`, the `lilbee-engine-llama-cpp` wheel, the llama.cpp
pack, and then `PATH`. If there is no wheel and no path is set, lilbee installs the pack on
first use.
A `llama-server` on `PATH` runs only when the pack is absent and cannot install, and
lilbee logs a warning that names the reason. To run your own build, set
`LILBEE_LLAMA_SERVER_PATH`. If that path is not a file or lilbee cannot read it, a launch
stops and names the reason, and `engine list` shows the same line.
`lilbee engine install llama.cpp` then stops with the same reason. Correct or clear the
path. To run the pack instead of the wheel, remove the wheel
with `pip uninstall lilbee-engine-llama-cpp`, then run `lilbee engine install`.

### Install from a local pack

To install with no network, copy the pack into the `packs` folder of the engines
folder. Keep the file name that the pack has in its
[release](https://github.com/tobocop2/lilbee-engine-packs/releases). Then run:

```bash
lilbee engine install <engine>
```

If the pack file does not match the pin of this lilbee version, lilbee installs nothing and names the file. Copy the file again from the address that the message names, or remove it from the `packs` folder to download it. A router archive in the `packs` folder and a pack file given with `--archive` follow the same rule.

To install from a pack file in another place, add `--archive`. This works only with a
pack file whose digest matches the pin of the engine. If the file is the pack of
another build, lilbee names that build and the pack that this computer takes:

```bash
lilbee engine install <engine> --archive /path/to/pack.tar.gz
```

### The router and the estimator

Every engine starts behind the llama-swap router, and lilbee reads GGUF models with gguf-parser.
`lilbee engine install` also installs both from their pinned upstream releases (MIT licence,
digest checked), so an install without llama.cpp can start its engine. The router goes into the
`router` folder of the engines folder and the estimator into the `gguf-parser` folder. Each one
also installs on first use. To install one with no network, copy its release file into the
`packs` folder (for example `llama-swap_285_linux_amd64.tar.gz` and `gguf-parser-linux-amd64`).

lilbee looks for each tool in this order: the engine that ships inside lilbee, the installed
release, then `PATH`. A tool from `PATH` is used in place of a download, and the lilbee log says
so and names the pinned version. lilbee does not use the copy inside an installed llama.cpp pack,
which can be older than the pin.

A router older than v259 still starts the engine. It cannot copy the output of an engine
that writes no log of its own (TEI, MLX, OVMS and others) into the router log. In that
case lilbee writes one warning to the lilbee log and lists it in `warnings` (code
`router_outdated`) in the `GET /api/health` answer. The warning names the version found.
The terminal interface shows no notice for it. To clear it, replace the router file with
a newer release. Download a release from the
[llama-swap releases](https://github.com/mostlygeek/llama-swap/releases), or remove the file
so that lilbee downloads its pinned router. Then restart lilbee. The warning stays in the
health answer until lilbee starts the engine again.

### Engines you install yourself

Lemonade has a pack for Linux x86_64 and Windows x86_64. Run `lilbee engine install lemonade`
to install it. lilbee uses an installed pack before the `lemond` on `PATH`. You can also install
Lemonade yourself. Unpack the `lemonade-embeddable`
archive from the Lemonade releases, then put the folder with `lemond` on `PATH`. On
Linux, the packages from the [Lemonade install
guide](https://lemonade-server.ai/docs/guide/install/) also install `lemond`. On
Windows, use the archive: the Windows installer has no `lemond`. lilbee finds
`lemond` on `PATH`, and `lilbee engine list` no longer lists lemonade as not
installed.

On a Linux computer with no XDNA2 NPU, `lemond` runs your GGUF models on the GPU or CPU through the
`llamacpp` recipe. `auto` never chooses Lemonade for a `gguf` model, so choose it by name.

On the first load of an NPU model, Lemonade downloads FastFlowLM for the `flm` recipe. The NPU kernels
of FastFlowLM are not open source. They are free only for non-commercial use and for companies
below a revenue limit. See the
[terms](https://github.com/ROCm/FastFlowLM/blob/v1.0.7/TERMS.md). lilbee does not ship
FastFlowLM, and the Lemonade pack of lilbee does not hold it, so you accept these terms yourself. The AMD
`ryzenai-server` has an end user licence agreement (EULA) that bars distribution of the software (section 3).
lilbee does not ship it for that reason.

OpenVINO Model Server (`ovms`) has a pack for Linux x86_64 and for Windows x86_64. Run `lilbee engine install ovms`
to install it. lilbee uses an installed pack before the `ovms` on `PATH`.
The pack holds the server with its libraries and its NPU plugin. It needs glibc 2.35 or newer and these system
libraries: libcurl, libxml2, OpenSSL 3, libuuid, zlib and, for the NPU, the Level Zero loader.
The Intel NPU target of `ovms` is experimental, not verified on NPU hardware.
Ubuntu 22.04 and 24.04 have them. The Windows pack holds the Microsoft Visual C++ runtime files
that the server needs. It has no video library.

A computer with no pack installs `ovms` by hand. Put `ovms/bin` on `PATH`. Follow the
[OpenVINO Model Server install guide](https://docs.openvino.ai/2026/model-server/ovms_docs_deploying_server_baremetal.html)
and take the archive from the
[2026.4.1 release](https://github.com/openvinotoolkit/model_server/releases/tag/v2026.4.1).
lilbee uses an installed pack first and the `ovms` on `PATH` second. When `ovms/lib` sits next
to `ovms/bin`, lilbee adds it to `LD_LIBRARY_PATH` for the server it starts. If your `ovms` has
another layout, set `LD_LIBRARY_PATH` yourself.

lilbee records the version it was tested with as the engine version, whatever version `ovms` is.

## Update an engine

Each lilbee release names one pack of each engine for each computer. An engine changes
only when you upgrade lilbee. There is no separate update command.

An upgrade keeps the engine build that you have. When the new release names another
version, `lilbee engine list`, the Engines tab and an engine start name the command:

```bash
lilbee engine install ENGINE
```

The command installs the new build. It replaces a build of the same version that came
from another pack.

lilbee runs only the build that the release names. At start, it removes the builds of an
older version of an engine only after the new build is installed, and never one that a
running engine uses. It keeps the builds of the new version in other backends, and every
build of llama.cpp. To remove a build at once, see [Remove a build](#remove-a-build).

To repair a broken engine pack after a release, lilbee publishes a higher build of the
pack and a patch release that names it.

## Remove a build

```bash
lilbee engine remove <engine> <version> <backend>
```

Use the three values that `engine list` shows. The removal frees the space of the
build.

Removing the engine build that the embedder runs on asks first, because the next
start runs the canary check on the index. `engine remove` takes `--yes`, the same
as `engine use`; see [A change to the embed engine](choose.md#a-change-to-the-embed-engine).
The REST route reads `confirm_embed_change` from the query. The MCP tool takes
`confirm_embed_change`. The `/engine remove` chat command and the Engines tab in
Settings ask the same question.

## Damaged engine folders

A damaged engine folder does not hide the other engines. `engine list`, the
`/engine list` chat command and the Engines tab in Settings show one line for each
damaged folder. The line names the folder and the fix: correct the permissions of
the folder, or remove it and run `lilbee engine install <engine>`. The line leaves
out the install if this computer cannot install the engine. If a read fails for a
cause other than the permissions, the line names that cause, and lilbee leaves the
folder as it is. `engine remove` clears a damaged build that it can read, also one
with a folder in the place of its record. A command that skips a folder in the
cleanup of old builds shows a warning with the folder.

## Install and remove engines in Settings

The Engines tab in Settings sits after the Models tab. It holds the preferred
engine, the `choose_engine_on_pick` setting and a table with one row per engine: the
version, the backend, the size, the state, and the roles that use it. Move to a row
and press Enter to install the engine, or to remove an installed build. Remove asks
first, and names the roles when a role uses the engine. An install runs as a task in
the task bar.

If every llama.cpp pack on disk differs from the pin, the tab also shows a llama.cpp row
that installs the listed pack. A pack of another version or backend stays until you remove
it. The install replaces a pack of the same version and backend. The row does not show if
lilbee has an engine wheel or if `LILBEE_LLAMA_SERVER_PATH` is set, because the pack would
not run. The `bundled` row is the `llama-server` from outside the packs: the engine
wheel, `LILBEE_LLAMA_SERVER_PATH` or `PATH`. It does not show when a pack serves, or when
the set path does not work.
