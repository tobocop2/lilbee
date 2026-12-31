#!/usr/bin/env bash
# Build the lilbee single-file binary with Nuitka.
#
# Args via env:
#   ASSET_NAME       output filename, e.g. lilbee-macos-arm64
#   PRODUCT_VERSION  Nuitka --product-version (int-tuple, e.g. 0.6.66.456)
#
# Run from the repo root after `uv sync --extra release --no-dev` and
# `uv pip install 'nuitka[onefile]==4.3.1'`.

set -euxo pipefail

ASSET_NAME="${ASSET_NAME:?ASSET_NAME is required}"
PRODUCT_VERSION="${PRODUCT_VERSION:?PRODUCT_VERSION is required (int-tuple, e.g. 0.6.66.456)}"

# python-multipart's multipart/ shim shadows the real multipart package; remove
# it so litestar gets the real module. Idempotent.
uv pip uninstall python-multipart >/dev/null 2>&1 || true

# Nuitka's onefile bootstrap CRC32s every cached file on every launch, which costs
# seconds of pure CPU before Python starts and cannot be covered by our splash.
# The patch adds a stamp fast path and renders the lilbee wordmark plus a real
# progress bar while unpacking. --forward under `set -e` fails the build if a
# Nuitka upgrade moves the source, rather than silently shipping a slow binary.
# TODO(upstream): once Nuitka/Nuitka#4028 lands, drop the fast path and keep only the splash.
NUITKA_ROOT=$(uv run --no-sync python -c "import nuitka, pathlib; print(pathlib.Path(nuitka.__file__).parent.parent)")
BOOTSTRAP_PATCH="$PWD/tools/wheel-build/onefile-bootstrap-lilbee.patch"
if ! patch --forward --dry-run -p1 -d "$NUITKA_ROOT" <"$BOOTSTRAP_PATCH" >/dev/null 2>&1; then
    if patch --reverse --dry-run -p1 -d "$NUITKA_ROOT" <"$BOOTSTRAP_PATCH" >/dev/null 2>&1; then
        echo "onefile bootstrap patch already applied"
    else
        echo "ERROR: onefile bootstrap patch does not apply to Nuitka at $NUITKA_ROOT" >&2
        exit 1
    fi
else
    patch --forward -p1 -d "$NUITKA_ROOT" <"$BOOTSTRAP_PATCH"
fi

# Bundle en_core_web_sm so concept extraction works in the frozen binary.
# It is loaded by name (spacy.load), never imported, so the Nuitka run below
# pulls in the package, its model data, and its distribution metadata.
# uv-managed Python ships without pip; install the matching wheel directly.
if ! uv run --no-sync python -c "import en_core_web_sm" >/dev/null 2>&1; then
    SPACY_VER=$(uv run --no-sync python -c "import spacy; print(spacy.__version__)")
    case "$SPACY_VER" in
        3.7.*) MODEL_VER="3.7.1" ;;
        3.8.*) MODEL_VER="3.8.0" ;;
        *)     MODEL_VER="3.8.0" ;;
    esac
    uv pip install \
        "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-${MODEL_VER}/en_core_web_sm-${MODEL_VER}-py3-none-any.whl"
fi

# Top-level *__mypyc*.so helpers (charset_normalizer, mypy) live at
# site-packages root, not inside the package dir, so --include-package-data
# misses them. Glob them explicitly; forward-compatible across version bumps.
SITE_PKG=$(uv run --no-sync python -c "import site; print(site.getsitepackages()[0])")
MYPYC_FLAGS=()
for f in "$SITE_PKG"/*__mypyc*.so; do
    [ -e "$f" ] || continue
    MYPYC_FLAGS+=("--include-data-files=$f=$(basename "$f")")
done

# Bundle the local inference engine when its package is installed. The release
# build installs packaging/engine-wheel after build_llama_server.sh fills its
# bin/ with the self-contained llama-server (binary + ggml/llama/mtmd libs with a
# baked rpath) plus the llama-swap and gguf-parser helpers, so
# --include-package-data ships the whole engine inside the onefile and the runtime
# resolver finds each via lilbee_engine_llama_cpp.get_*_path(). Optional so a build without
# the engine wheel still succeeds (resolver falls back to PATH).
LLAMA_SERVER_FLAGS=()
if uv run --no-sync python -c "import lilbee_engine_llama_cpp" >/dev/null 2>&1; then
    # --include-package pulls the __init__.py and every bin/*.so, the
    # libggml-cpu-<variant>.so dispatch modules alike (Nuitka places a bare .so
    # beside the binary verbatim); versioned .so.N files and the bundled
    # libvulkan.so.1 ride --include-package-data along with the executables.
    LLAMA_SERVER_FLAGS+=(--include-package=lilbee_engine_llama_cpp)
    LLAMA_SERVER_FLAGS+=(--include-package-data=lilbee_engine_llama_cpp)
    # Platform gap: --include-package-data keeps the extensionless executables on
    # Linux/macOS but drops the macOS .dylib / Windows .dll closure AND the
    # Windows .exe executables (Nuitka routes those through its DLL/program
    # handling, discarding what nothing it scans references) -- shipping a server
    # that cannot start or is not found. Force every engine file in verbatim with
    # --include-data-files (rpath and exec bit preserved), EXCEPT .so: those are
    # already included via --include-package above, and data-files-ing a .so
    # FATALs with an extension/data conflict.
    ENGINE_BIN=$(uv run --no-sync python -c "import lilbee_engine_llama_cpp, pathlib; print(pathlib.Path(lilbee_engine_llama_cpp.__file__).parent / 'bin')")
    for _f in "${ENGINE_BIN}"/*; do
        [ -f "${_f}" ] || continue
        case "${_f}" in
            *.so | *.so.* ) continue ;;
        esac
        LLAMA_SERVER_FLAGS+=(--include-data-files="${_f}=lilbee_engine_llama_cpp/bin/$(basename "${_f}")")
    done
fi

# Spawned via `python -m`, so Nuitka's import following can miss them; include
# them explicitly or the subprocess dies in the frozen build only. The splash
# runner is never statically imported at all; the Vulkan probe is imported for
# its JSON decoder but is entered as a module, and a probe that cannot start
# reads as "the loader has no opinion", which would degrade GPU classification
# silently on exactly the builds users install. The engine reaper is never
# statically imported; without it no reaper reports running, so every engine
# is bound to its builder and a peer loses the engine when the builder exits.
CHILD_MODULE_FLAGS=(
    --include-module=lilbee.runtime._splash_runner
    --include-module=lilbee.providers.fleet.vulkan_probe
    --include-module=lilbee.providers.fleet.engine_reaper
)

# Third-party notices. The executable carries the licence text of each distribution of the build
# environment, which includes each distribution that it bundles, in lilbee/third_party, and
# `lilbee licenses` prints them. The collector reads the
# dist-info folders of the build environment, not of the lock: Nuitka bundles each installed package
# that the program imports, also through an optional import of a dependency, so the lock does not
# name what the executable holds and the environment does. The build tool Nuitka is not bundled.
# The collector stops the build, under `set -e`, when a package names a GPL-family licence or has no licence
# file. tools/qa/assert_executable_notices.py checks the built tree against these texts after the
# build.
NOTICE_PROJECT=packaging/lilbee-executable
# Packages that the executable leaves out. The compiler does not follow them, the collector skips
# their licence texts, and assert_executable_notices.py checks the built tree for them.
EXCLUDED_LIST=packaging/lilbee-executable/excluded-packages.txt
EXCLUDED_FLAGS=()
while read -r _ package; do
    EXCLUDED_FLAGS+=("--nofollow-import-to=$package")
done < <(sed -e 's/#.*//' -e '/^[[:space:]]*$/d' "$EXCLUDED_LIST" | tr -d '\r')
NOTICE_STAGE=build/notices
NOTICE_OUT="${NOTICE_STAGE}/third_party"
mkdir -p build
# purelib, not getsitepackages()[0]: on Windows the first entry is the prefix. tr drops the CR.
NOTICE_SITE=$(uv run --no-sync python -c "import sysconfig; print(sysconfig.get_path('purelib'))" | tr -d '\r')
uv run --no-sync python tools/wheel-build/stage_notice_closure.py --runtime nuitka --driver playwright "$NOTICE_SITE" "$NOTICE_STAGE" nuitka
mkdir -p "$NOTICE_OUT"
uv run --no-sync python -I tools/wheel-build/collect_python_licences.py \
    --mpl "$NOTICE_STAGE/mpl.txt" \
    --allow-gnu-text "$NOTICE_PROJECT/gnu-text-allowed.txt" \
    --index "$NOTICE_OUT/NOTICES.txt" \
    --without "$EXCLUDED_LIST" \
    "$NOTICE_STAGE/lib/site-packages" "$NOTICE_OUT" "$NOTICE_STAGE/terms.txt" \
    "$NOTICE_PROJECT/supplied-licences.txt"
uv run --no-sync python -I tools/wheel-build/mpl_pypi_notice.py \
    "$NOTICE_STAGE/mpl.txt" "$NOTICE_PROJECT/SOURCE-MPL-2.0" "$NOTICE_OUT/SOURCE-MPL-2.0"

# The runtime that Nuitka links into the executable, and the interpreter with its libraries, are
# bundled too. The first comes from Nuitka's own dist-info (staged above). The second comes from the
# python-build-standalone `full` archive of the release that built the interpreter: its PYTHON.json
# names each library that the interpreter links and its licence text. uv writes that release tag to
# the BUILD file of the install. A uv that writes none stops the build.
PY_PREFIX=$(uv run --no-sync python -c "import sys; print(sys.base_prefix)" | tr -d '\r')
PY_VERSION=$(uv run --no-sync python -c "import platform; print(platform.python_version())" | tr -d '\r')
PBS_TAG=$(uv run --no-sync python -c "import pathlib, sys; b = pathlib.Path(sys.base_prefix, 'BUILD'); print(b.read_text(encoding='utf-8').strip() if b.is_file() else '')" | tr -d '\r')
case "$PBS_TAG" in
    [0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]) ;;
    *) echo "ERROR: the interpreter at $PY_PREFIX has no BUILD file naming its python-build-standalone release, so its library notices cannot be read. Install it with a current uv." >&2; exit 1 ;;
esac
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64)  PBS_TARGET="x86_64-unknown-linux-gnu-pgo+lto" ;;
    Darwin-arm64)  PBS_TARGET="aarch64-apple-darwin-pgo+lto" ;;
    Darwin-x86_64) PBS_TARGET="x86_64-apple-darwin-pgo+lto" ;;
    MINGW*-*|MSYS*-*|CYGWIN*-*) PBS_TARGET="x86_64-pc-windows-msvc-pgo" ;;
    *) echo "ERROR: no python-build-standalone target for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac
# The build unpacks the python-build-standalone metadata with zstd; a missing zstd stops it here.
zstd --version
PBS_DIR="$NOTICE_STAGE/pbs"
PBS_NAME="cpython-${PY_VERSION}+${PBS_TAG}-${PBS_TARGET}-full.tar.zst"
PBS_URL="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_TAG}"
mkdir -p "$PBS_DIR"
curl -fsSL --retry 3 -o "$PBS_DIR/SHA256SUMS" "${PBS_URL}/SHA256SUMS"
PBS_SHA256=$(awk -v name="$PBS_NAME" '$2 == name { print $1 }' "$PBS_DIR/SHA256SUMS")
if [ -z "$PBS_SHA256" ]; then
    echo "ERROR: the python-build-standalone release $PBS_TAG lists no $PBS_NAME" >&2
    exit 1
fi
curl -fsSL --retry 3 -o "$PBS_DIR/full.tar.zst" "${PBS_URL}/${PBS_NAME//+/%2B}"
PBS_GOT=$(uv run --no-sync python -I -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())" "$PBS_DIR/full.tar.zst" | tr -d '\r')
if [ "$PBS_GOT" != "$PBS_SHA256" ]; then
    echo "ERROR: $PBS_NAME does not match the sha256 that the release lists" >&2
    exit 1
fi
zstd -dc "$PBS_DIR/full.tar.zst" | tar -x -C "$PBS_DIR" python/PYTHON.json python/licenses
uv run --no-sync python -I tools/wheel-build/collect_python_licences.py \
    --interpreter "$PBS_DIR/python" "$PY_PREFIX" "$NOTICE_OUT/python-${PY_VERSION}" "$NOTICE_STAGE/terms.txt"
cp -R "$NOTICE_STAGE/runtime/." "$NOTICE_OUT/"
printf '%s\n' \
    "The folder python-${PY_VERSION} holds the notices of the interpreter and of the libraries that it links." \
    "The folder nuitka-runtime holds the notices of the runtime that the compiler links into the executable." \
    "The folder playwright-driver holds the notices of the browser driver, its Node.js runtime and its npm packages." \
    >> "$NOTICE_OUT/NOTICES.txt"

# One cache directory per build: two builds of one version sharing {VERSION}
# rewrite each other's files, which fails on Windows while the other build runs.
ONEFILE_BUILD_KEY=${ASSET_NAME#lilbee-}
ONEFILE_BUILD_KEY=${ONEFILE_BUILD_KEY%.exe}

# hf_xet is included explicitly so the package configuration's hf_xet metadata
# is emitted: Nuitka only ships metadata for a distribution whose top-level
# module it actually compiled.
#
# filelock loads its read-write and soft lock classes on first access by module
# name, which Nuitka cannot follow. Without the whole package, importing
# ReadWriteLock or AsyncReadWriteLock raises ImportError at startup.
#
# huggingface_hub loads its utils submodules lazily from a name table, which
# Nuitka cannot follow. Without the whole package, scan_cache_dir is missing.
#
# The compiled part of pyarrow imports pyarrow.acero by name when it joins or
# groups a table, which Nuitka cannot follow. Without the module, an export
# stops with ModuleNotFoundError.
#
# lilbee finds its engines by walking the engines package and importing each
# module by a computed name, which Nuitka cannot follow either.
#
# lilbee reads its own data files (TUI styles, built-in profiles, the engine
# pack record) at runtime. --include-package-data=lilbee ships every one of
# them, as the wheel does, so a new data file needs no new flag here. A .py file
# is compiled into the binary, so a file that another interpreter runs by path rides its
# own --include-data-files flag: hermes_probe.py in hermes's interpreter, and
# mlx_guard.py in the interpreter of the mlx pack.
uv run --no-sync python -m nuitka \
    --mode=onefile \
    --user-plugin=tools/wheel-build/playwright_node_verbatim.py \
    --user-plugin=tools/wheel-build/playwright_generated_bytecode.py \
    --user-package-configuration-file=tools/wheel-build/lilbee.nuitka-package.config.yml \
    --no-deployment-flag=self-execution \
    --onefile-as-archive \
    --onefile-cache-mode=cached \
    --onefile-tempdir-spec="{CACHE_DIR}/lilbee/{VERSION}-${ONEFILE_BUILD_KEY}" \
    --product-name=lilbee \
    --product-version="$PRODUCT_VERSION" \
    --output-filename="$ASSET_NAME" \
    --output-dir=dist \
    --report=build/nuitka-report.xml \
    --assume-yes-for-downloads \
    --nofollow-import-to=*.tests.* \
    --nofollow-import-to=tkinter --nofollow-import-to=_tkinter \
    --include-package=lancedb            --include-package-data=lancedb \
    --include-package=tree_sitter_language_pack --include-package-data=tree_sitter_language_pack \
    --include-package=tiktoken           --include-package-data=tiktoken \
    --include-package=tiktoken_ext       --include-package-data=tiktoken_ext \
    --include-package-data=numpy \
    --include-package=xberg          --include-package-data=xberg \
    --include-package=liter_llm          --include-package-data=liter_llm \
    --include-package=crawlberg          --include-package-data=crawlberg \
    --include-package=ada_url            --include-package-data=ada_url \
    --include-package=playwright \
    --enable-plugin=spacy \
    --include-package=spacy              --include-package-data=spacy \
    --include-package=en_core_web_sm     --include-package-data=en_core_web_sm \
    --spacy-language-model=en_core_web_sm \
    --include-package=graspologic_native --include-package-data=graspologic_native \
    --include-package=textual            --include-package-data=textual \
    --include-package=rich               --include-package-data=rich \
    --include-package=litestar           --include-package-data=litestar \
    --include-package=mcp                --include-package-data=mcp \
    --include-package=hf_xet \
    --include-package=huggingface_hub \
    --include-package=filelock \
    --include-module=pyarrow.acero \
    --include-package=lilbee.providers.fleet.engines \
    --include-distribution-metadata=lilbee \
    --include-distribution-metadata=liter-llm \
    --include-distribution-metadata=spacy \
    --include-distribution-metadata=en_core_web_sm \
    --include-distribution-metadata=catalogue \
    --include-distribution-metadata=lancedb \
    --include-package-data=lilbee \
    --include-data-files=src/lilbee/cli/launchers/probes/hermes_probe.py=lilbee/cli/launchers/probes/hermes_probe.py \
    --include-data-files=src/lilbee/providers/fleet/guard/mlx_guard.py=lilbee/providers/fleet/guard/mlx_guard.py \
    --include-data-dir=plugins/lilbee/skills/lilbee-mcp=lilbee/skills/lilbee_mcp \
    --include-data-dir=packages/lilbee/plugin=lilbee/agent_plugin \
    --include-data-dir="$NOTICE_OUT"=lilbee/third_party \
    "${CHILD_MODULE_FLAGS[@]}" \
    "${EXCLUDED_FLAGS[@]}" \
    "${MYPYC_FLAGS[@]}" \
    "${LLAMA_SERVER_FLAGS[@]}" \
    src/lilbee/__main__.py
