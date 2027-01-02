# Wheel build scripts

Top-level scripts called by `build-multigpu.yml` (the engine wheel),
`build-gpu-executables.yml`, and `release.yml` (the standalone executables).
Each script runs locally (`bash tools/wheel-build/<script>.sh`) and in CI with
the same behavior, so a developer can reproduce a CI build off-runner.

## What lives here

- `cmake_args.sh` — emits the per-OS / per-backend `CMAKE_ARGS` string (the
  ggml compile flags). Single source of truth for compile flags.
- `fetch_vulkan_sdk.sh`: gets the pinned Linux Vulkan SDK from the mirror and checks its sha256
- `install_gpu_toolkit.sh` — installs the build-time GPU SDK on the runner
  (Vulkan SDK on Linux/Windows; CUDA Toolkit when `BACKEND=cuXXX`; ROCm when
  `BACKEND=rocm`; no-op on macOS where Metal ships with the OS).
- `build_llama_server.sh` — builds the self-contained `llama-server` (binary +
  ggml/llama/mtmd libs with a baked rpath) into the `lilbee-engine-llama-cpp` wheel
  package's `bin/` for the requested backend.
- `write_engine_pin.sh` — writes the wheel's engine pin: the source versions and
  the backend. The step that builds or installs the wheel runs it, because a
  mirror or cache hit skips `build_llama_server.sh`.
- `bundle_rocm_runtime.sh` — packs the ROCm userspace `llama-server` links
  (discovered by walking `DT_NEEDED`, plus the rocBLAS Tensile kernels) beside
  the binary, so an AMD user needs only a kernel driver and six host libraries
  (libnuma, libelf, libdrm, libdrm_amdgpu, zlib, zstd; the script bundles none
  of them). Called by `build_llama_server.sh` for the rocm backend; tested on its
  own.
- `build_hipblas_without_solver.sh` — builds libhipblas from the rocm-libraries tag
  that matches the SDK, with `BUILD_WITH_SOLVER=OFF`. The SDK copy calls rocSOLVER,
  which the pack does not ship, so ggml could not load the HIP backend with it. The
  bundler runs this script and packs its output in place of the SDK copy.
- `llama_gpu_manylinux.sh` — builds the Linux CPU, Vulkan or ROCm engine pack in the
  manylinux_2_34 image for the build workflow of the engine-packs repository.
- `pack_compiler_cache.sh`: with `SCCACHE_DIR` set to an absolute path, the Linux llama.cpp,
  ik_llama.cpp and text-embeddings-inference pack builds put a pinned sccache in front of each
  compiler. The folder holds the cache between builds. A failed download of sccache leaves the
  build without the cache.
- `pack_mistralrs.sh` — builds and checks the mistral.rs engine pack of one cell. The
  engine-packs repository runs it through its `scripts/pack.sh`, which sets the variables
  the script names at its top.
- `pack_ovms.sh` — builds and checks the OpenVINO Model Server engine pack of the Linux or
  Windows cell that `engines/ovms.env` pins. It repacks the Ubuntu 22 release archive or the
  Windows zip (`repack_ovms.py`: links become files, the headers and the speech library are left
  out, and a Windows archive with an ffmpeg library is refused), adds the Visual C++ runtime on
  Windows, writes the archive with `bin/`, `lib/` (Linux), `licenses/` and `pack.json`, and runs
  `check_ovms_pack.py` and the server of the unpacked archive (`ovms --version`).
  The engine-packs repository runs it through its `scripts/pack.sh`.
- `pack_lemonade.sh`: builds and checks the Lemonade engine pack of the Linux or Windows
  cell that `engines/lemonade.env` pins. It repacks the Ubuntu release archive or the Windows
  zip (`repack_lemonade.py`: the `lemonade` client is dropped, the licence of each linked
  library is added, and any FastFlowLM file is refused), adds `libdrm_amdgpu.so.1` from the
  Ubuntu package on Linux, writes the archive and runs `check_lemonade_pack.py` and the
  server of the unpacked archive (`lemond --version` and the `/v1/health` route). The engine-packs repository runs it
  through its `scripts/pack.sh`.
- `check_mistralrs_pack.sh` — unpacks a built mistral.rs pack and checks its name and
  `pack.json`, the macOS floor of the Metal libraries (`metal_floor.py`), the licences, that
  each DLL and exe of a Windows pack imports only a DLL that the pack holds or Windows provides
  (`tools/qa/assert_engine_bundle.py --imports-only`), and that the tool starts.
  `pack_mistralrs.sh` runs it before the pack leaves the build.
- `pack_tei.sh` — builds and checks the text-embeddings-inference engine pack of one
  cell, in the same way. A Linux cell builds in the manylinux image (`tei_manylinux.sh`),
  the macOS cell on the Mac. `tei_pack.sh` stages the router and its licences,
  `check_tei_pack.py` checks the archive and `smoke_tei.sh` starts its router. auditwheel and
  delocate read a throwaway wheel of the router, and the pack holds no wheel.
- `pack_ik.sh` — builds and checks the ik_llama.cpp engine pack of one cell, in the same
  way. The server builds in the manylinux image (`ik_llama_manylinux.sh`), and
  `check_ik_pack.py` checks the notices and the licence expression of the archive.
- `pack_llama.sh`: builds the llama.cpp engine pack of one cell, in the same way. Every
  cell compiles the server from the source pin in `engine-versions.env`. A Linux cell builds
  it in the manylinux image (`llama_gpu_manylinux.sh`, `llama_cuda_manylinux.sh`); a macOS or
  Windows cell builds it on the runner with `build_llama_server.sh`. `llama_cuda_notice.py`
  writes the NVIDIA notice.
  The pack is a plain archive with `bin/`, `licenses/` and `pack.json` (`pack_archive.py`).
- `check_llama_pack.sh`: unpacks a built llama.cpp pack, checks its files, licences and
  libraries for the backend and the host, and starts the server. It refuses a pack that
  holds llama-swap or gguf-parser, and a Metal pack whose Metal library does not load
  CoreGraphics. `pack_llama.sh` runs it before the pack leaves the build.
- `pack_mlx.sh` — builds and checks the mlx engine pack of its one macOS cell, in the same
  way. `mlx_pack.sh` builds the pack root from the pins of `engines/mlx.env`: `bin/`, `python/`,
  `mlx_embed_server.py` and `licenses/`. delocate reads a throwaway wheel of the tree, and the
  pack holds no wheel. The script checks the licence expression and the archive, and starts the
  chat server of the unpacked archive.
- `pack_common.sh` — the functions that the pack scripts share.
- `build-tools.constraints` — the pinned Python build tools of the packs.
  `tei-tools-linux.constraints` and `tei-tools-macos.constraints` add the ones that only one
  build of the text-embeddings-inference pack needs.
  `ik-tools.constraints` pins the ones that build the ik_llama.cpp server.
  `mlx-tools-macos.constraints` pins uv and delocate for the mlx pack.
  `tei-check-tools.constraints` pins the zstd and LZ4 decoders that the TEI pack check uses on CUDA packs.
  `llama-tools-linux.constraints` does the same for the llama.cpp pack.
  `windows-bundle-tools.constraints` pins pefile, which the Windows packs of mistral.rs,
  llama.cpp, OpenVINO Model Server and Lemonade use to read import tables. It is not a build tool. A Windows pack prunes each
  bundled Visual C++ runtime DLL that no file of the pack imports
  (`tools/qa/assert_engine_bundle.py --prune-runtime`).
- `check_glibc_floor.sh` — fails when a file in a pack imports glibc above 2.34
  or libstdc++ above 3.4.29.
- `check_ik_repro.sh` — decides whether two or more CUDA builds of one ik commit
  are equal. Every file must be byte-equal, except `libggml.so`: its host code
  (`.text`, `.rodata`, `.dynsym`, `.dynstr`) must be equal and its GPU code may differ.
- `build_lilbee_binary.sh` — Nuitka one-file build of the lilbee standalone
  executable, bundling the engine wheel built above.

## Environment contract

Scripts read these env vars:

- `LLAMA_CPP_REPO` / `LLAMA_CPP_REF` — the llama.cpp repo and ref to build
  from (optional; the build script defaults to the pin in engine-versions.env).
- `BACKEND` — one of `cpu`, `vulkan`, `metal`, `cu121`, `cu122`, `cu123`,
  `cu124`, `rocm`.
- `LLAMA_BUILD_DIR` — output directory for the built/fetched wheel.
- `RUNNER_OS` — `Linux`, `macOS`, or `Windows`. (CI sets this; locally,
  scripts auto-detect.)

A script that doesn't make sense for the requested OS+backend combination
(`metal` on Linux, for example) exits with a non-zero status and a clear
error.
