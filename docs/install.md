# Installing lilbee

Use a package manager if you have one, so updates come through it. If you have none, the install script fetches the right build for your hardware.

```sh
# macOS / Linux
curl -fsSL https://lilbee.sh/install.sh | sh
```

```powershell
# Windows
irm https://lilbee.sh/install.ps1 | iex
```

Then check that it runs:

```bash
lilbee self-check    # downloads ~720 MB of test models if none are installed; runs an inference and an embedding
lilbee               # start the terminal app and pick your models
```

## Two kinds of install

- **A self-contained bundle** (start here). This is the standalone binary, the install script, and the Homebrew, AUR, Nix, Docker, Flatpak, Snap, Scoop and npm builds. Each one carries its own Python, `llama.cpp` and all the optional extras. It is one large download, and the first start unpacks it once.
- **Into your own Python** with `pip` or `uv`. This is the developer route. You manage the environment, and lilbee downloads the model engine the first time a model needs it. See [pip and uv](#pip-and-uv).

## Every channel

| How                   | Command                                                                                  | Notes |
| --------------------- | ---------------------------------------------------------------------------------------- | ----- |
| **Homebrew**          | `brew install tobocop2/tap/lilbee`                                        | macOS (Apple silicon and Intel) and Linux x86_64. Below macOS 15 it installs the [compat build](#on-older-macos). Clears the macOS quarantine flag for you. |
| **AUR**               | `paru -S lilbee`                                                                         | Arch Linux. Works with `yay`, `pacaur` or any helper. |
| **Docker**            | `docker run --rm -v lilbee-data:/home/lilbee/data ghcr.io/tobocop2/lilbee:latest --help` | GHCR image, tagged by version and `latest`. Mount a volume at `/home/lilbee/data`. The `:cuda` and `:rocm` tags carry the vendor builds. |
| **Nix**               | `nix run github:tobocop2/lilbee`                                                         | NixOS, nix-darwin, or any host with nix. On Linux the flake bundles `glibc`, `libgomp` and `vulkan-loader`, so it runs on bare NixOS. |
| **Flatpak**           | `flatpak remote-add --if-not-exists tobocop2 https://tobocop2.github.io/flatpak/tobocop2.flatpakrepo && flatpak install tobocop2 io.github.tobocop2.lilbee` | Linux x86_64. Needs the [Flathub remote](https://flathub.org/setup) for the runtime. Run it with `flatpak run io.github.tobocop2.lilbee`, or add `alias lilbee='flatpak run io.github.tobocop2.lilbee'` to your shell rc. Data lives under `~/.var/app/io.github.tobocop2.lilbee/`. A single-file `lilbee.flatpakref` is on the [release page](https://github.com/tobocop2/lilbee/releases/latest). |
| **Snap**              | `curl -LO https://github.com/tobocop2/lilbee/releases/latest/download/lilbee-linux-x86_64.snap && sudo snap install ./lilbee-linux-x86_64.snap --dangerous --classic` | Linux x86_64. The snap is sideloaded, so snapd calls it `--dangerous` (unsigned) and it does not auto-update. Run the same command again to upgrade. |
| **Scoop**             | `scoop install git; scoop bucket add lilbee https://github.com/tobocop2/scoop-lilbee; scoop install lilbee` | Windows x86_64. Scoop needs git to add a bucket. The install reads your NVIDIA driver and picks the CUDA build (555.85+ gets cu125, 551.61+ gets cu124), else the Vulkan build. If you added the bucket before 2026-09-08, run `scoop bucket rm lilbee` and add it again. |
| **Scoop, test version** | `scoop install git; scoop bucket add lilbee https://github.com/tobocop2/scoop-lilbee; scoop install lilbee-rc` | Windows x86_64. A test version: the newest release candidate, as the command `lilbee-rc`, beside a stable `lilbee`. Vulkan build only, also with an NVIDIA card. See [Test a release candidate](#test-a-release-candidate). |
| **npm**               | `npm install -g lilbee`                                                                  | macOS, Linux x86_64 and Windows, Node 18+. A small launcher: on first run it detects your hardware, downloads the matching binary, verifies it and caches it. `lilbee prepare` does this ahead of time. `npx -y lilbee mcp` runs the MCP server for agent hosts. |
| **Install script**    | `curl -fsSL https://lilbee.sh/install.sh \| sh`<br>`irm https://lilbee.sh/install.ps1 \| iex` | Detects your hardware (CUDA, ROCm, Metal or the AVX baseline) and refuses a download whose SHA-256 does not match the release's `SHA256SUMS`. Installs one file to `~/.local/bin` (Windows: `%LOCALAPPDATA%\Programs\lilbee`) and adds it to your PATH. `LILBEE_NO_MODIFY_PATH=1` skips the PATH change. `LILBEE_INSTALL_DIR`, `LILBEE_RELEASE` and `LILBEE_VARIANT` set the folder, the release and the build. Run it again to upgrade. To uninstall, delete the file. |
| **Standalone binary** | [download for your platform](https://github.com/tobocop2/lilbee/releases/latest)        | One file with its own Python. Linux needs glibc 2.34+. The macOS and Windows builds are unsigned: if Gatekeeper blocks a browser download, run `xattr -d com.apple.quarantine ./lilbee-macos-arm64`. |

The Flatpak repository moved. If you installed from the old address, `flatpak update` finds no new release until you run `flatpak remote-modify --url=https://tobocop2.github.io/flatpak/repo/ lilbee`. If Flatpak says the remote is not found, run `flatpak remotes --columns=name,url` and use the name beside the old address. Use the name of your remote where this page says `tobocop2`.

## Test a release candidate

A release candidate (`X.Y.ZrcN`) is for testers. It is on [its GitHub pre-release](https://github.com/tobocop2/lilbee/releases) and, for Windows, in the Scoop package `lilbee-rc`. To use the install script, give it the candidate's tag:

```bash
curl -fsSL https://lilbee.sh/install.sh | LILBEE_RELEASE=vX.Y.ZrcN sh
```

```powershell
$env:LILBEE_RELEASE = "vX.Y.ZrcN"; irm https://lilbee.sh/install.ps1 | iex
```

On Windows with Scoop, add the bucket and install the package:

```powershell
scoop install git; scoop bucket add lilbee https://github.com/tobocop2/scoop-lilbee; scoop install lilbee-rc
```

It adds the command `lilbee-rc` and leaves a stable `lilbee` as it is. `scoop update lilbee-rc` gets the next candidate. The agent setups for Claude Code and pi start `lilbee`, not `lilbee-rc`.

`lilbee-rc` and `lilbee` use the same data folder. To keep them apart, set `LILBEE_DATA` to another folder before you run `lilbee-rc`, so that each version has its own library. In PowerShell, `$env:LILBEE_DATA` stays set until you close the window, so start the stable `lilbee` in another window.

A candidate does not update itself. When the final version is out, install it with the command under [Every channel](#every-channel).

## NVIDIA (CUDA)

The default Vulkan build works on NVIDIA cards. The CUDA build is faster, and it avoids the Vulkan loader crash on Windows machines with both an iGPU and a dGPU. The CUDA runtime is bundled, so you need only the NVIDIA driver.

|              | Command |
| ------------ | ------- |
| **Homebrew** | `brew install tobocop2/tap/lilbee-cuda` |
| **AUR**      | `paru -S lilbee-cuda` |
| **Nix**      | `nix run github:tobocop2/lilbee#lilbee-cuda` |
| **Flatpak**  | `flatpak install tobocop2 io.github.tobocop2.lilbee.cuda` |
| **Scoop**    | `scoop install lilbee-cuda` (cu125 in one download, driver 555.85+. The plain `lilbee` install also picks CUDA, but downloads the Vulkan build first.) |
| **Binary**   | [`lilbee-linux-x86_64-cu125`](https://github.com/tobocop2/lilbee/releases/latest) or [`lilbee-windows-x86_64-cu125.exe`](https://github.com/tobocop2/lilbee/releases/latest) |
| **pip**      | `pip install --pre lilbee` |
| **uv**       | `uv tool install --prerelease=allow lilbee` |

A `pip` or `uv` install downloads the CUDA engine pack on its own when it finds a usable NVIDIA driver. If the regular `lilbee` is already installed: on AUR, `paru -S lilbee-cuda` replaces it. On Homebrew and Scoop, uninstall `lilbee` first. For an older driver, `cu124` and `cu121` ship as Linux binaries on the release page.

## AMD (ROCm)

The default Vulkan build works on AMD cards and stays the fallback when ROCm is not set up. The ROCm build is faster. It bundles the ROCm userspace, so you need only the amdgpu kernel driver. Linux only.

|              | Command |
| ------------ | ------- |
| **Homebrew** | `brew install tobocop2/tap/lilbee-rocm` |
| **AUR**      | `paru -S lilbee-rocm` |
| **Nix**      | `nix run github:tobocop2/lilbee#lilbee-rocm` |
| **Flatpak**  | `flatpak install tobocop2 io.github.tobocop2.lilbee.rocm` |
| **Binary**   | [`lilbee-linux-x86_64-rocm`](https://github.com/tobocop2/lilbee/releases/latest) |
| **pip**      | `pip install --pre lilbee` |
| **uv**       | `uv tool install --prerelease=allow lilbee` |

A `pip` or `uv` install downloads the ROCm engine pack for a supported card on Linux. The pack needs the NUMA library: install `libnuma1` on Debian and Ubuntu, or `numactl-libs` on Fedora and RHEL. Without the library, an Instinct card (MI200, MI300 or MI350) gets the CPU pack, and a Radeon card gets the Vulkan pack. A Radeon card that the ROCm pack has no code for also gets the Vulkan pack. On Windows, a Radeon card gets the Vulkan pack. The Vulkan pack needs the Vulkan loader. The ROCm engine needs read and write access to `/dev/kfd`, which you usually get from the `render` and `video` groups. The ROCm pack is experimental: it was not run on an AMD GPU.

Supported cards: MI100 (gfx908), MI200 (gfx90a), MI300 (gfx942), MI350 (gfx950), RDNA2 (gfx1030), RDNA3 (gfx1100, gfx1101 and gfx1102), RDNA3.5 APUs (gfx1150 and gfx1151) and RDNA4 (gfx1200 and gfx1201). ROCm 7 has no GEMM kernels for the MI50, so the MI50 needs the Vulkan build. The ROCm userspace and the kernels for each card ship inside the build.

## Intel (OpenVINO)

The default Vulkan build works on Intel graphics. A `pip` or `uv` install downloads the Vulkan engine pack for Intel graphics on Linux and Windows. The pack needs the Vulkan loader.

The OpenVINO engine pack serves chat on an Intel GPU or an Intel NPU. It is opt-in: `auto` never chooses it. Linux x86_64 only.

|             | Command |
| ----------- | ------- |
| **Install** | `lilbee engine install openvino` |
| **Use**     | `lilbee engine prefer openvino`, or `lilbee engine use chat <model> openvino` for one model |
| **Check**   | `lilbee engine list` |

Any install channel can run these commands. The install checks that this computer has an Intel GPU or an Intel NPU. If it has neither, the command names what is missing and installs nothing. The download is 67 MB. It carries the OpenVINO runtime, but not the Intel GPU compute runtime or the Intel NPU driver. Install those from your distribution or from Intel. See [the engine table](engines/README.md) for more on the engine.

## Older CPUs (pre-AVX2)

Intel CPUs before 2013 and AMD CPUs before Zen lack [AVX2](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions#Advanced_Vector_Extensions_2), and the normal build stops on them at start with a message that names AVX2. The `lilbee-compat` build runs on any x86-64 CPU back to about 2008.

|              | Command |
| ------------ | ------- |
| **Homebrew** | `brew install tobocop2/tap/lilbee-compat` |
| **AUR**      | `paru -S lilbee-compat` |
| **Nix**      | `nix run github:tobocop2/lilbee#lilbee-compat` |
| **Scoop**    | `scoop install lilbee-compat` |
| **Flatpak**  | `flatpak install tobocop2 io.github.tobocop2.lilbee.compat` |
| **Snap**     | `curl -LO https://github.com/tobocop2/lilbee/releases/latest/download/lilbee-compat-linux-x86_64.snap && sudo snap install ./lilbee-compat-linux-x86_64.snap --dangerous --classic` |
| **Binary**   | [`lilbee-compat-linux-x86_64`](https://github.com/tobocop2/lilbee/releases/latest), [`lilbee-compat-windows-x86_64.exe`](https://github.com/tobocop2/lilbee/releases/latest), or [`lilbee-compat-macos-x86_64`](https://github.com/tobocop2/lilbee/releases/latest) (pre-AVX2 Intel Macs, for example the 2013 Mac Pro) |
| **Binary + GPU** | [`lilbee-compat-linux-x86_64-cu124`](https://github.com/tobocop2/lilbee/releases/latest) (NVIDIA, driver 550+) or [`lilbee-compat-linux-x86_64-rocm`](https://github.com/tobocop2/lilbee/releases/latest) (AMD). These need a CPU with AVX (2011+). |
| **pip**      | `pip install --pre lilbee 'lancedb==0.40.0+compat' --extra-index-url https://lilbee.sh/compat/`. lilbee downloads the engine pack for your hardware on first use. The `llama.cpp` packs run on CPUs without AVX2. |

Use a bundled build if you can. The compat package index carries only the patched lancedb, so the `pip` row installs lilbee only. lilbee downloads the engine pack for your hardware the first time a model needs it (see [The engine](#the-engine)). To use your own engine instead, set `LILBEE_LLAMA_SERVER_PATH` to a `llama-server` that runs on your CPU.

For an older CPU with an NVIDIA GPU (AVX, 2011+), `lilbee-compat-cuda` is the compat build with CUDA 12.4. It needs NVIDIA driver 550+ on Linux and 551.61+ on Windows.

|              | Command |
| ------------ | ------- |
| **Homebrew** | `brew install tobocop2/tap/lilbee-compat-cuda` |
| **AUR**      | `paru -S lilbee-compat-cuda` |
| **Nix**      | `nix run github:tobocop2/lilbee#lilbee-compat-cuda` |
| **Scoop**    | `scoop install lilbee-compat-cuda` |
| **Flatpak**  | `flatpak install tobocop2 io.github.tobocop2.lilbee.compat-cuda` |
| **Snap**     | `curl -LO https://github.com/tobocop2/lilbee/releases/latest/download/lilbee-compat-linux-x86_64-cu124.snap && sudo snap install ./lilbee-compat-linux-x86_64-cu124.snap --dangerous --classic` |
| **Docker**   | `docker run --rm --gpus all ghcr.io/tobocop2/lilbee:compat-cuda --help` |
| **Binary**   | [`lilbee-compat-linux-x86_64-cu124`](https://github.com/tobocop2/lilbee/releases/latest) or [`lilbee-compat-windows-x86_64-cu124.exe`](https://github.com/tobocop2/lilbee/releases/latest) |

The limit comes from [lancedb](https://lancedb.github.io/lancedb/)'s AVX2 wheels. The compat build uses a [lancedb fork](https://github.com/tobocop2/lance) that picks instructions at run time. A 👍 on the upstream [lance PR](https://github.com/lance-format/lance/pull/6630) helps it land.

### Put the compat lancedb back after `uv sync` (Linux)

In a source checkout, `uv sync` installs the normal lancedb wheel on Linux and replaces a compat one. The next start then stops with the AVX2 message. To fix it, run this command after each sync. It reads the locked lancedb version and installs the compat wheel of the same version:

```bash
uv pip install --reinstall --no-deps --default-index https://lilbee.sh/compat/ \
  "lancedb==$(uv pip show lancedb | awk '/^Version:/ {sub(/\+compat$/, "", $2); print $2}')+compat"
```

The command is safe to run twice.

Start lilbee with `uv run --no-sync lilbee`. Plain `uv run` syncs first and replaces the compat wheel again.

## On older macOS

The main Mac builds need macOS 15. The compat Mac builds run on macOS 12.3 to 14 on Apple silicon, and on macOS 12 to 14 on Intel. No build runs on an older macOS.

| Channel | macOS 15 and newer | macOS 12 to 14 (Apple silicon: 12.3 to 14) |
| ------- | ------------------ | ------------------------------------------ |
| **Executable** | `lilbee-macos-arm64` or `lilbee-macos-x86_64` | [`lilbee-compat-macos-arm64`](https://github.com/tobocop2/lilbee/releases/latest) or [`lilbee-compat-macos-x86_64`](https://github.com/tobocop2/lilbee/releases/latest) |
| **Homebrew** | `brew install tobocop2/tap/lilbee` | The same command. Homebrew picks the compat build. |
| **npm** | `npm install -g lilbee` | The same command. The launcher picks the compat build. |
| **Install script** | `curl -fsSL https://lilbee.sh/install.sh \| sh` | `curl -fsSL https://lilbee.sh/install.sh \| LILBEE_VARIANT=compat sh` |
| **pip** | [pip and uv](#pip-and-uv) | The commands below |

The compat build bundles old-macOS builds of xberg, the crawler and the model client, because their PyPI wheels need a newer macOS. pip takes each one from its fork's release, by URL and sha256. For pip on Apple silicon, install them with lilbee:

```bash
pip install --pre lilbee --only-binary xberg,crawlberg,liter-llm \
  'xberg @ https://github.com/tobocop2/xberg/releases/download/v1.5.4%2Bcompat/xberg-1.5.4%2Bcompat-cp311-abi3-macosx_11_0_arm64.whl#sha256=b85501e681238030e5796a75693988adee53deb7d465941ca587f2705911eb3e' \
  'crawlberg @ https://github.com/tobocop2/crawlberg/releases/download/v1.13.0%2Bcompat/crawlberg-1.13.0%2Bcompat-cp311-abi3-macosx_11_0_arm64.whl#sha256=98a09b976b29d25196c7c977dd4474d62816202abea29d45d11bab4ed02dbc18' \
  'liter-llm @ https://github.com/tobocop2/liter-llm/releases/download/v2.7.0%2Bcompat/liter_llm-2.7.0%2Bcompat-cp311-abi3-macosx_11_0_arm64.whl#sha256=039ad3029b89b666d591768b2465883c138408855573dcb5eee00df823e21bcf'
```

On Intel, the command also takes the patched lancedb from the compat index:

```bash
pip install --pre lilbee --only-binary xberg,crawlberg,liter-llm,lancedb \
  'xberg @ https://github.com/tobocop2/xberg/releases/download/v1.5.4%2Bcompat/xberg-1.5.4%2Bcompat-cp311-abi3-macosx_11_0_x86_64.whl#sha256=fbfc2f9c885e57886046ccc8602a602d6b0a75602f7da90fca44ed221f3acce3' \
  'crawlberg @ https://github.com/tobocop2/crawlberg/releases/download/v1.13.0%2Bcompat/crawlberg-1.13.0%2Bcompat-cp311-abi3-macosx_11_0_x86_64.whl#sha256=b2c6981eba2f3689c55e5a98915dd2159459b917157ee0878a1e297a58a012aa' \
  'liter-llm @ https://github.com/tobocop2/liter-llm/releases/download/v2.7.0%2Bcompat/liter_llm-2.7.0%2Bcompat-cp311-abi3-macosx_11_0_x86_64.whl#sha256=82fd22b6a2b7f5e2ebe27940caf79aa3a74fa1918c1b439bba347945381669ad' \
  'lancedb==0.40.0+compat' --extra-index-url https://lilbee.sh/compat/
```

lilbee downloads the engine pack the first time a model needs it, as on any other computer (see [The engine](#the-engine)). No pack exists for Intel Macs, and the Metal pack needs macOS 14. If no pack runs on your Mac, lilbee says so. Then set `LILBEE_LLAMA_SERVER_PATH` to your own `llama-server`.

A Mac on macOS 15 or newer never needs these pins.

## Linux runtime requirements

The Linux executable bundles the Vulkan loader, so it starts on any distro. The Vulkan engine pack does not: the loader comes from the driver install on the host. GPU detection reads adapters through the system loader. Without `libvulkan1`, a computer with an AMD or Intel GPU gets the CPU pack, unless it can use the ROCm pack. Most desktop distros (Ubuntu 22.04+, Pop!\_OS, Mint) ship it. On a bare image, install it once:

- Arch, Manjaro: `sudo pacman -S vulkan-icd-loader`
- Fedora, RHEL: `sudo dnf install vulkan-loader`
- Debian, Ubuntu: `sudo apt-get install libvulkan1`

## OCR

For scanned PDFs and images, install [Tesseract](https://github.com/tesseract-ocr/tesseract) (`brew install tesseract` or `apt install tesseract-ocr`), or use a [GGUF vision model](usage.md#vision-models).

## pip and uv

Use this route to work on lilbee, or to import it as a library. Python 3.11 to 3.14.

On Linux with a glibc older than 2.38 (Debian 12, Ubuntu 22.04, RHEL 9), `pip` and `uv` build one dependency from source. Install a C compiler first. The build downloads a Rust toolchain if the computer has none.

| How             | Command | Notes |
| --------------- | ------- | ----- |
| **pip**         | `pip install --pre lilbee` | Runs on any x86_64 CPU with AVX2 (2013+). |
| **uv**          | `uv tool install --prerelease=allow lilbee` | Same package as pip; fetches a Python for you if you need one. |
| **From source** | `git clone https://github.com/tobocop2/lilbee && cd lilbee && uv sync && uv run lilbee` | Needs `git` and `uv`. |

The package holds no engine. A source checkout has no engine binaries either: run `lilbee engine install`, or set `LILBEE_LLAMA_SERVER_PATH` to your own `llama-server`. The bundled builds carry their own engine. If a bundled build reports a missing engine, install it again: `brew reinstall lilbee` on Homebrew, `npm install -g lilbee` on npm, or a fresh download of the standalone binary.

lilbee builds no engine for Windows on ARM64 or Linux on ARM64. See [Install, list and remove engine builds](engines/install.md) for what works there.

### The engine

`llama-server` runs every model. It is not part of the lilbee package. Run `lilbee engine install` once to download the engine pack. If you skip this step, lilbee installs the pack the first time a model needs it. The pack goes into lilbee's engine cache and lilbee checks its digest.

A computer with no network needs the pack copied into the `packs` folder of the engine cache by hand. The error from a failed download names the file to copy.

lilbee picks the pack for your hardware. It takes the first row of this table that fits.

| Computer | Pack |
| -------- | ---- |
| Apple silicon | Metal |
| Linux or Windows on x86_64, NVIDIA with a usable driver | CUDA |
| Linux on x86_64, a supported AMD card and the NUMA library | ROCm |
| Linux or Windows on x86_64, AMD or Intel graphics and the Vulkan loader | Vulkan |
| Any other x86_64 Linux or Windows computer | CPU |

A usable NVIDIA driver offers CUDA 12.4 or newer, and the card has compute capability 5.0 or newer. The [ROCm section](#amd-rocm) names the supported AMD cards. An NVIDIA card with an older driver gets no CUDA pack. If no other GPU pack fits, lilbee installs the CPU pack and logs a warning that names the reason.

No pack exists for Linux on ARM, Windows on ARM, or Intel Macs. On a computer with AMD or Intel graphics that no pack can use, lilbee installs the CPU pack and logs a warning that names the GPU vendor. On those computers, use a bundled build, or set `LILBEE_LLAMA_SERVER_PATH` to a `llama-server` built for your hardware.

### Optional extras

Add extras in brackets, for example `pip install --pre 'lilbee[crawler,providers]'`. The bundled builds already include all three. The model engine is not an extra; see [The engine](#the-engine).

| Extra         | What it adds |
| ------------- | ------------ |
| `[crawler]`   | Crawl a docs site or wiki to markdown and search it offline. |
| `[providers]` | Hosted model providers for chat, vision or embeddings while other roles stay local, and Ollama or LM Studio as a backend. The TUI flags when a hosted role is active. |
| `[graph]`     | Concept-graph search: finds related ideas that keyword search misses. No extra model calls. |

The [usage guide](usage.md#optional-extras) covers how to configure each one.

## Update notice

lilbee tells you when a newer release exists and names the upgrade command for the way you installed it. The terminal UI shows a notice when it starts. A command shows one line on stderr after its output, only in a terminal and never with `--json`. The HTTP, MCP and ACP servers make no check, and a source checkout shows no notice.

lilbee asks GitHub for the latest release at most once a day, also when the request fails, and the request sends nothing about you or your documents. GitHub sees your IP address, as with any web request. Without a network, nothing is shown. To turn the check off, set `LILBEE_RELEASE_CHECK_URL` (or the `release_check_url` setting) to an empty value.

## Hardware requirements

**Minimum:** an Apple silicon Mac or a 64-bit Intel or AMD CPU from 2013 or later, with 8 GB RAM and 2 GB disk. For older CPUs, see [Older CPUs](#older-cpus-pre-avx2).

| Platform           | Minimum | Recommended |
| ------------------ | ------- | ----------- |
| **macOS arm64**    | Apple silicon (M1 or newer), macOS 15+ | M-series Pro, Max or Ultra |
| **macOS x86_64**   | Intel Mac with AVX (Ivy Bridge or newer), macOS 15+ | Quad-core Intel with 16+ GB RAM |
| **Linux x86_64**   | 64-bit Intel or AMD from 2013+ ([`x86-64-v3`](https://en.wikipedia.org/wiki/X86-64#Microarchitecture_levels)) | Modern CPU with an NVIDIA, AMD or Intel Arc GPU |
| **Windows x86_64** | 64-bit Intel or AMD from 2013+ (`x86-64-v3`), Windows 10/11 | Modern CPU with a GPU |
| **Linux ARM64**    | No engine: use a remote model server, or a `llama-server` that you build | |

Macs on macOS 12 to 14 use the compat builds (see [On older macOS](#on-older-macos)).

| Resource | Minimum | Recommended |
| -------- | ------- | ----------- |
| **RAM**  | 8 GB | 16 to 32 GB to keep chat, embedding, rerank and vision models warm together. The real footprint depends on the model sizes and quantizations you pick. |
| **GPU**  | none (CPU-only works) | Apple silicon (Metal), NVIDIA, AMD or Intel Arc (Vulkan), or the CUDA and ROCm builds |
| **Disk** | 2 GB | 10+ GB for several models |
