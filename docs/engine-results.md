# Engine results

This page records what each managed engine did in its recorded run. Most rows are results of the strict output check. The check is the same one that [Preset results](preset-results.md) describes, with more steps. Two rows are manual runs of one chat request, and two rows are logs of a device list or an abort.

## How the check runs

A recording proxy sits between lilbee and the engine. It saves each request and each answer in `tests/conformance/fixtures/engines/<recording>.json`. The recorder also writes `<recording>.log` beside it. The log holds the engine version, the host, the backend, the model ids and one line for each step.

A test replays each recording with no engine and checks that the results are the same. A step is "pass" only when a run on the real engine gave it.

| Role | Steps |
|---|---|
| chat | Chat template, tool call with arguments, `json_object`, `json_schema`, reasoning split, context overflow |
| embed | Vectors in input order, one size, finite, no near copies |
| rerank | One score for each document, and the best score is for the right document |
| vision | A red image answers "red" and a blue image does not |
| all | `named`: the log line and the status name the engine that served the request |

A role that the engine does not claim has no row. A missing claim is `skip`, not `pass`.

## Recordings

A recording is taken when an engine is added and on each pin bump. The Fixture column names the recording of each row. A row with no fixture has no recording yet. A test compares each row with its fixture and fails when they differ. It also fails when a fixture has no row.

The Machine column names the machine that the recording names. The Version column is the engine version that the recorder saved.

| Recording | Roles | Machine | Result | Version | Fixture |
|---|---|---|---|---|---|
| llama.cpp-cpu | chat, embed, rerank, vision | CPU host | pass, 10 of 10 steps | 1.12032.1 | `llama.cpp-cpu.json` |
| llama.cpp-cuda | chat, embed, rerank, vision | NVIDIA GeForce RTX 3090 | pass, 10 of 10 steps | memory-20261019-152820 62be051e9 llama-server 0.7.0-dev (build 1, commit 62be051) | `llama.cpp-cuda.json` |
| llama.cpp-cpu-inline | chat | CPU host | pass, 7 of 7 steps | 1.12032.1 | `llama.cpp-cpu-inline.json` |
| mistralrs-cpu | chat, embed, vision | CPU host | pass, 9 of 9 steps | mistralrs 0.9.5 v0.9.5 cpu | `mistralrs-cpu.json` |
| mistralrs-cuda | chat, embed, vision | NVIDIA GPU | not recorded |  |  |
| tei-cpu | embed, rerank | CPU host | pass, 3 of 3 steps | 1.9.4 BAAI/bge-small-en-v1.5,BAAI/bge-reranker-base cpu-1.9 | `tei-cpu.json` |
| tei-cuda | embed, rerank | NVIDIA GeForce RTX 3090 | pass, 3 of 3 steps | 1.9.4 BAAI/bge-small-en-v1.5,BAAI/bge-reranker-base cuda-source-1.9.4 | `tei-cuda.json` |
| infinity-cpu | embed, rerank | CPU host | pass, 3 of 3 steps | 0.0.80 BAAI/bge-small-en-v1.5,BAAI/bge-reranker-base torch-cpu | `infinity-cpu.json` |
| openvino-cpu | chat | Intel i7-10750H | manual run: 1 chat request, HTTP 200, no strict steps | llama-server 0.8.0-dev (build 12020, commit 0ec4027a2) openvino 2026.4.1 | `openvino-cpu.json` |
| openvino-gpu | chat | Intel i7-10750H | manual run: 1 chat request, HTTP 200, no strict steps | llama-server 0.8.0-dev (build 12020, commit 0ec4027a2) openvino 2026.4.1 | `openvino-gpu.json` |
| openvino-gpu-no-runtime | none | Intel i7-10750H | fail: the server aborts and does not fall back to the CPU | llama.cpp b12020 ubuntu-openvino-2026.4.1-x64 | `openvino-gpu-no-runtime.log` |
| openvino-two-gpu | none | AMD Ryzen 5 8645HS | pass: `--list-devices` shows one CPU and two GPU devices |  | `openvino-two-gpu.list-devices.log` |
| lemonade-ryzen-ai | chat, embed | Ryzen AI machine with an XDNA2 NPU | not recorded, no machine |  |  |
| ik-llama-cuda | chat, embed | NVIDIA L4 | pass, 8 of 8 steps | ik_llama.cpp 0+gitacb18b1da8df linux-x86_64-cuda | `ik-llama-cuda.json` |
| mlx-embed-rerank-metal | embed, rerank | Apple M3 Pro | pass, 3 of 3 steps | 0.32.2 | `mlx-embed-rerank-metal.json` |
| mlx-metal | chat, embed, rerank | Apple M3 Pro | pass, 9 of 9 steps | 0.32.2 | `mlx-metal.json` |
| mlx-metal-macos15 | chat, embed, rerank | Apple Paravirtual device | pass, 9 of 9 steps | 0.32.2 | `mlx-metal-macos15.json` |
| llama-metal | chat, embed, rerank | Apple M3 Pro | pass, 9 of 9 steps | 1.12032.1 | `llama-metal.json` |
| ovms-intel-igpu | chat | Intel machine | not recorded, no machine |  |  |
| ovms-intel-npu | embed, rerank | Intel NPU machine | not recorded, no machine |  |  |
| geniex-snapdragon-npu | chat | Snapdragon X machine | not recorded, no machine |  |  |
| llama-vulkan-linux | chat, embed, rerank, vision | NVIDIA GeForce RTX 3090 | pass, 10 of 10 steps | llama.cpp 1.12032.1 linux-x86_64-vulkan | `llama-vulkan-linux.json` |
| ovms-cpu | chat, embed, rerank, vision | CPU host | pass, 10 of 10 steps | ovms 2026.4.1 linux-x86_64-openvino | `ovms-cpu.json` |
| mistralrs-cuda-sm89 | chat, embed, vision | NVIDIA L4 | pass, 9 of 9 steps | mistral.rs 0.9.5 linux-x86_64-cuda-sm89 | `mistralrs-cuda-sm89.json` |
| tei-cuda-sm75 | embed, rerank | Tesla T4 | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm75 | `tei-cuda-sm75.json` |
| tei-cuda-sm89 | embed, rerank | NVIDIA L4 | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm89 | `tei-cuda-sm89.json` |
| mistralrs-cuda-sm86 | chat, embed, vision | NVIDIA GeForce RTX 3090 | pass, 9 of 9 steps | mistral.rs 0.9.5 linux-x86_64-cuda-sm86 | `mistralrs-cuda-sm86.json` |
| tei-cuda-sm80 | embed, rerank | NVIDIA A100-SXM4-80GB | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm80 | `tei-cuda-sm80.json` |
| mistralrs-cuda-sm80 | chat, embed, vision | NVIDIA A100-SXM4-80GB | pass, 9 of 9 steps | mistral.rs 0.9.5 linux-x86_64-cuda-sm80 | `mistralrs-cuda-sm80.json` |
| mistralrs-cuda-sm120 | chat, embed, vision | NVIDIA GeForce RTX 5090 | pass, 9 of 9 steps | mistral.rs 0.9.5 linux-x86_64-cuda-sm120 | `mistralrs-cuda-sm120.json` |
| tei-cuda-sm90 | embed, rerank | NVIDIA H100 80GB HBM3 | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm90 | `tei-cuda-sm90.json` |
| mistralrs-cuda-sm90 | chat, embed, vision | NVIDIA H100 80GB HBM3 | pass, 9 of 9 steps | mistral.rs 0.9.5 linux-x86_64-cuda-sm90 | `mistralrs-cuda-sm90.json` |
| tei-cuda-sm100 | embed, rerank | NVIDIA B200 | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm100 | `tei-cuda-sm100.json` |
| mistralrs-cuda-sm100 | chat, embed, vision | NVIDIA B200 | pass, 9 of 9 steps | mistral.rs 0.9.5 linux-x86_64-cuda-sm100 | `mistralrs-cuda-sm100.json` |
| llama-windows-cuda | chat, embed, rerank, vision | Tesla T4 | pass, 10 of 10 steps | llama.cpp 1.12032.1 windows-x86_64-cuda | `llama-windows-cuda.json` |
| llama-windows-vulkan | chat, embed, rerank, vision | Tesla T4 | pass, 10 of 10 steps | llama.cpp 1.12032.1 windows-x86_64-vulkan | `llama-windows-vulkan.json` |
| llama-windows-cpu | chat, embed, rerank, vision | CPU host | pass, 10 of 10 steps | llama.cpp 1.12032.1 windows-x86_64-cpu | `llama-windows-cpu.json` |
| mistralrs-windows-cpu | chat, embed, vision | CPU host | pass, 9 of 9 steps | mistral.rs 0.9.5 windows-x86_64-cpu | `mistralrs-windows-cpu.json` |
| ovms-windows-cpu | chat, embed, rerank, vision | CPU host | pass, 10 of 10 steps | ovms 2026.4.1 windows-x86_64-openvino | `ovms-windows-cpu.json` |
| tei-cuda-sm120 | embed, rerank | NVIDIA GeForce RTX 5090 | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm120 | `tei-cuda-sm120.json` |
| tei-cuda-sm120-r570 | embed, rerank | NVIDIA RTX PRO 6000 Blackwell Server Edition | pass, 3 of 3 steps | tei 1.9.4 linux-x86_64-cuda-sm120 | `tei-cuda-sm120-r570.json` |
| tei-metal-macos15 | embed, rerank | Apple Paravirtual device | pass, 3 of 3 steps | tei 1.9.4 macos-arm64-metal | `tei-metal-macos15.json` |
| mistralrs-metal | chat, embed, vision | Apple M3 Pro | pass, 9 of 9 steps | mistral.rs 0.9.5 macos-arm64-metal | `mistralrs-metal.json` |

`tei-cuda-sm120-r570` is a driver-floor recording of the same cell. It ran on NVIDIA driver 570.211.01, and the driver files `tei-cuda-sm120-r570.nvidia-smi.txt`, `tei-cuda-sm120-r570.nvidia-smi-query.txt` and `tei-cuda-sm120-r570.driver-version.txt` sit beside it in the fixtures folder.

**Experimental.** An engine is experimental on a device while its row in the coverage table (`src/lilbee/providers/fleet/engines/coverage.json`) has no record. A record is a comparison record (`compared`) or a hardware recording (`recorded`). `lilbee engine list` ends the line of such an engine with ", experimental: not run on" and the device names, for example ", experimental: not run on Intel Arc graphics and Intel NPU", and then prints this note: "Experimental: built and tested without the real device. If you run it, report the result at https://github.com/tobocop2/lilbee/issues." A cell with no row in the table has no record either, and the line names it by its raw key, for example ", experimental: not run on linux-arm64-cpu". The JSON list and `/api/engines` carry the same devices in the `experimental` field, by engine. For a `gguf` or `mlx` model, `auto` never chooses an experimental engine, except the bundled llama.cpp. GenieX and FastFlowLM are servers and do not appear in `lilbee engine list`. If you run lilbee on such a device, report the result in the [GitHub issues](https://github.com/tobocop2/lilbee/issues).
