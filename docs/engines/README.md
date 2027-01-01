# Engines

lilbee runs on eight engines. It used to run only on llama.cpp. An engine is the server
that loads a model and runs it. lilbee starts every engine behind the llama-swap router.
The format of a model decides which engines can load it, and the hardware of the computer
decides which engines can run it.

These pages explain the engines:

- This page lists the engines that lilbee runs.
- [How auto chooses an engine](auto.md) explains the default choice for each role and
  each kind of hardware.
- [Choose the engine of a model](choose.md) shows the CLI, the TUI, REST and MCP.
- [Install, list and remove engine builds](install.md) shows how to get an engine and
  how to remove it.
- [Engine results](../engine-results.md) records what each engine did on each device.

## The engines

| Engine | Formats | Roles | Hardware | How you get it | Chosen by `auto` | Why choose it |
|---|---|---|---|---|---|---|
| `llama.cpp` | `gguf` | chat, embed, rerank, vision | CPU, NVIDIA (CUDA), AMD (ROCm on Linux), AMD and Intel graphics (Vulkan), Apple Silicon (Metal) | bundled; a pack installs on first use | yes | It is the default. It serves all four roles on every kind of hardware. Recorded runs cover the CPU, the NVIDIA GPU, the Vulkan GPU, the Apple GPU and Windows. The AMD GPU is not recorded. |
| `ik_llama.cpp` | `gguf` | chat, embed | Linux x86_64: CPU, and NVIDIA (CUDA) | pack | no, opt-in | It is a variant of llama.cpp for GGUF chat and embed. lilbee has no recorded reason to prefer it over llama.cpp. Recorded runs cover the CPU, compared against llama.cpp, and an NVIDIA L4. |
| `mistral.rs` | `gguf`, `safetensors` | chat, embed, vision | Linux x86_64: CPU, and NVIDIA (CUDA); Windows x86_64: CPU; macOS 15 on Apple Silicon: Metal | pack | for `safetensors` models; `gguf` is opt-in | It loads `safetensors` models, so embed and vision run from the original weights. Recorded runs cover Linux and Windows CPUs, NVIDIA cards from an A100 to an RTX 5090, and the Apple GPU. |
| `tei` | `safetensors` | embed, rerank | Linux x86_64: CPU, and NVIDIA (CUDA); macOS on Apple Silicon: Metal | pack | for `safetensors` models, when `mistral.rs` is not installed, does not serve the role or does not list the architecture | It serves embed and rerank from `safetensors` models. Recorded runs cover the CPU, NVIDIA cards from a T4 to a B200 (including sm120), and the Apple GPU. |
| `mlx` | `mlx` | chat, embed, rerank | Apple Silicon, macOS 14 or newer | pack | yes, for `mlx` models on Apple Silicon | It is native on Apple Silicon. It is the default there for `mlx` models when installed, and GGUF models stay on llama.cpp. Recorded runs cover an Apple M3 Pro and macOS 15. |
| `openvino` | `gguf` | chat | Linux x86_64 with an Intel GPU or an Intel NPU | pack | no, opt-in | It runs GGUF chat on an Intel GPU or an Intel NPU. Recorded runs are one chat request on the Intel CPU and one on the Intel integrated graphics; the CPU device runs only on a computer with an Intel GPU or an Intel NPU. When the engine is installed, its own device list decides: a list with no Intel GPU and no Intel NPU refuses the engine. The Intel Arc graphics and the Intel NPU are not recorded. |
| `ovms` | `openvino` | chat, embed, rerank, vision | Linux x86_64 and Windows x86_64: CPU, Intel GPU, Intel NPU | pack | for `openvino` models | It is the one engine that offers embed and rerank on the Intel NPU. Recorded runs cover all four roles on the Intel CPU on Linux and on Windows. The Intel integrated graphics, the Intel Arc graphics and the Intel NPU are not recorded. On Windows, the Intel integrated graphics on Windows, the Intel Arc graphics on Windows and the Intel NPU on Windows are not recorded. |
| `lemonade` | `xdna`, `gguf` | chat, embed | AMD XDNA2 NPU on Linux or Windows x86_64; a GPU or the CPU on Linux x86_64 with no XDNA2 NPU | pack | for `xdna` models; `gguf` is opt-in | It runs chat and embed on an AMD XDNA2 NPU, or GGUF models on a computer with no XDNA2 NPU. The AMD XDNA2 NPU is not recorded, because no machine has run it. |

The recorded results check the output of an engine, not its speed. The table makes no
claim about speed.

For `gguf` and `mlx` models, `auto` chooses only `llama.cpp` and `mlx`: every other
engine runs them only when you choose it with `lilbee engine use` or `lilbee engine
prefer`. For `safetensors`, `openvino` and `xdna` models, `auto` chooses the first
installed engine that fits. See [How auto chooses an engine](auto.md).

A pick of a `safetensors`, `openvino` or `xdna` model saves its engine, so a later
install does not move the model. If that engine is your preferred engine, the pick saves
nothing and the model follows the preference. In the app, a pick asks to download a
missing engine first. A saved chat that you open again asks the same way.

`lilbee engine list` shows only the engines that this computer can run.

## Choose an engine and a device

lilbee chooses an engine for each role from the format of the model and the hardware of
the computer. To override the choice for one model, run `lilbee engine use`. To override
it for every model, run `lilbee engine prefer`. See [Choose the engine of a
model](choose.md).

lilbee also places each role on the GPUs of the computer. To pin a role to a GPU, run
`lilbee placement set`. To see the plan first, run `lilbee placement preview`. See
[Tuning GPU placement](../usage.md#tuning-gpu-placement).

## Install an engine

To install an engine pack, run `lilbee engine install <engine>`. To list the builds, run
`lilbee engine list`. To remove a build, run
`lilbee engine remove <engine> <version> <backend>`. The server has routes for the same
actions. See [Install, list and remove engine builds](install.md).

## Recorded results

[Engine results](../engine-results.md) lists each recorded run with its machine and its
result. A row with no fixture is not recorded yet. A test compares each row with its
fixture.

## Notes on each engine

llama.cpp is the bundled engine. The standalone executables carry it. The Python
package does not. If no `llama-server` is on the computer, the llama.cpp pack installs
the first time a model needs it.

ik_llama.cpp needs a CPU with AVX2 (x86_64) or NEON (ARM). The CUDA build needs Linux
x86_64, a driver that offers CUDA 12.4 and a card of compute capability 7.5 or newer.
Other Linux x86_64 hosts get the CPU build.

lilbee sends a key to the engines that it starts. mistral.rs and the model server that
Lemonade starts do not ask for the key.

mistral.rs serves chat, embed and vision, but not rerank. For embed, it does not load
GGUF models. The CUDA build needs Linux x86_64, a driver that offers CUDA 12.8 and a
card of compute capability 8.0 or newer. All cards of the host must be of one
generation. Other Linux x86_64 hosts get the CPU build. On Windows it runs on the CPU.
The Metal build needs macOS 15.

The mistral.rs packs include software developed by the OpenSSL Project for use in the
OpenSSL Toolkit (http://www.openssl.org/) and cryptographic software written by Eric Young
(eay@cryptsoft.com).

TEI (text-embeddings-inference) serves embed and rerank only. On Linux x86_64 it
uses CUDA on a card of compute capability 7.5 or newer with a driver that offers CUDA 12.8,
and the CPU on other hosts.
On a Turing card (compute capability 7.5, for example a T4) TEI runs in float32. It holds
a float32 model in full, not as float16.
TEI does not run on Windows.

mlx (mlx-lm) needs Apple Silicon and macOS 14 or newer. It serves chat, embed and rerank.
Chat runs on mlx-lm's server. Embed and rerank run on lilbee's own server in the same pack,
for Qwen3-Embedding and Qwen3-Reranker models only. lilbee refuses any other `#mlx` model for
the embedding or the reranker role, and names the supported family. lilbee loads `#mlx` models
with it and does not offer it on an older macOS.

OpenVINO serves chat on the CPU, an Intel GPU or an Intel NPU. lilbee offers it only on
Linux x86_64, on a computer with an Intel GPU or an Intel NPU. On the NPU, a role runs
with one slot and a context of at most 512 tokens. OpenVINO serves embed or rerank only
when you choose it for that role and its answers match llama.cpp on the same model file.
lilbee checks this with fixed texts before it serves the role. If the answers differ, lilbee
refuses the role, keeps your stored choice, and tells you to choose llama.cpp for the role.
The Intel NPU target of OpenVINO is experimental, not verified on NPU hardware.
`auto` never picks OpenVINO. The OpenVINO pack carries the
OpenVINO runtime, but not the Intel GPU compute runtime or the Intel NPU driver.
Install those from your distribution or from Intel. The OpenVINO runtime in the pack
is under Apache-2.0, so no licence step is needed. To install the pack, run
`lilbee engine install openvino`. See [Install an engine](install.md#install-an-engine).

OpenVINO Model Server (`ovms`) serves chat, embed and rerank of OpenVINO IR models
(`org/repo#openvino`) on the CPU, an Intel GPU or an Intel NPU. It is the one engine
that offers embed and rerank on the Intel NPU. lilbee offers the NPU target only on a
computer with an Intel NPU. lilbee has a recorded run of OpenVINO Model Server on an
Intel CPU, and none on an Intel GPU or an Intel NPU. The Intel NPU target of OpenVINO Model Server is experimental,
not verified on NPU hardware. To install it, run `lilbee engine install ovms`. See [Install an
engine](install.md#install-an-engine).

Lemonade serves chat and embed models. It does not serve rerank or a separate vision role.
On an AMD XDNA2 NPU it runs `xdna` models through its `flm` recipe. lilbee has no recorded
run of Lemonade on an NPU. On a Linux x86_64 computer with no XDNA2 NPU, it runs the GGUF
models that lilbee already downloaded, on the GPU or the CPU, through its `llamacpp` recipe.
A chat model with a projector also reads images. For `gguf` models, choose `lemonade` by
name. For `xdna` models, `auto` chooses it when it is installed. lilbee cannot read the NPU list on Windows, so a Windows computer gets `xdna`
models only. To install it, run `lilbee engine install lemonade`. See [Install an
engine](install.md#install-an-engine). To use a Lemonade that you installed, see [Engines you
install yourself](install.md#engines-you-install-yourself).

The Lemonade pack of lilbee holds `lemond` and no FastFlowLM. The terms of FastFlowLM
limit commercial use by company revenue, so lilbee does not redistribute it. On the first
load of an NPU model, `lemond` downloads FastFlowLM on your computer, and you accept its
terms there.

## Experimental engines

NPU engines and NPU servers are experimental. lilbee has no recorded run on NPU
hardware. For an engine with a device that has no record, such as an NPU engine
(Lemonade, OpenVINO or OpenVINO Model Server), `lilbee engine list` ends the line with
", experimental: not run on" and the device names, for example ", experimental: not run
on Intel Arc graphics and Intel NPU". For `gguf` and `mlx` models, `auto` never
chooses an experimental engine, except llama.cpp. GenieX and FastFlowLM are servers and do not appear in
`lilbee engine list`. The tests use fixtures and fake servers. If you run lilbee on an
NPU, report the result in the [GitHub issues](https://github.com/tobocop2/lilbee/issues).
