#!/bin/sh
# Run accept.py at the base on a Linux x86_64 host with no AMD GPU. Usage: job.sh <work dir>
# <work dir>/acc holds accept.py and logs/.
W=$1
export UV_PYTHON_INSTALL_DIR=$W/uvpy UV_PYTHON_PREFERENCE=only-managed
PATH=$HOME/.local/bin:/usr/local/bin:$PATH
BASE=733597438c945c83b708f63692d28fe627d0ffe8
REL=https://github.com/tobocop2/lilbee-engine-packs/releases/download
done_with() {
    echo "DONE rc=$1"
    exit "$1"
}
mkdir -p "$W/wheels" "$W/packs" "$W/models" || done_with 2
[ -d "$W/src" ] || git clone -q https://github.com/tobocop2/lilbee "$W/src" || done_with 2
git -C "$W/src" checkout -q "$BASE" || done_with 2
mkdir -p "$W/src/docs/acceptance/2459/logs"
cp "$W/acc/accept.py" "$W/src/docs/acceptance/2459/accept.py" || done_with 2
cp "$W/acc/logs/mi300x-pinned.log" "$W/acc/logs/mi300x-next.log" "$W/src/docs/acceptance/2459/logs/" || done_with 2
cd "$W/src" || done_with 2
timeout 600 uv python install 3.12 < /dev/null || done_with 2
PY=$(timeout 60 uv python find 3.12) || done_with 2
timeout 1200 uv sync -q --locked --python "$PY" < /dev/null || done_with 2
for spec in \
    rocm-1.12032.1:engine-packs-20261121-llama:1.12032.1-3.rocm \
    rocm-1.13614.1:engine-packs-20261223-llama4:1.13614.1-3.rocm \
    cpu-1.12032.1:engine-packs-20261121-llama:1.12032.1-3.cpu; do
    name=${spec%%:*}
    rest=${spec#*:}
    tag=${rest%%:*}
    ver=${rest#*:}
    whl=lilbee_engine_llama_cpp-$ver-py3-none-manylinux_2_34_x86_64.whl
    [ -f "$W/wheels/$whl" ] || timeout 900 curl -sSfL --retry 3 -o "$W/wheels/$whl" "$REL/$tag/$whl" || done_with 2
    sha256sum "$W/wheels/$whl"
    [ -d "$W/packs/$name" ] || timeout 900 unzip -q "$W/wheels/$whl" -d "$W/packs/$name" || done_with 2
done
[ -f "$W/models/chat.gguf" ] || timeout 900 curl -sSfL --retry 3 -o "$W/models/chat.gguf" \
    https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf || done_with 2
[ -f "$W/models/embed.gguf" ] || timeout 900 curl -sSfL --retry 3 -o "$W/models/embed.gguf" \
    https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf || done_with 2
echo "== why the check is blind: what llama-server links"
for name in rocm-1.12032.1 rocm-1.13614.1; do
    bin=$(find "$W/packs/$name" -name llama-server -type f)
    dir=$(dirname "$bin")
    echo "$name: ldd llama-server HIP sonames: $(LD_LIBRARY_PATH=$dir ldd "$bin" | grep -cE 'libamdhip64|librocblas|libhipblas')"
    echo "$name: ldd libggml-hip.so HIP sonames: $(LD_LIBRARY_PATH=$dir ldd "$dir/libggml-hip.so" | grep -cE 'libamdhip64|librocblas|libhipblas')"
done
timeout 2400 .venv/bin/python docs/acceptance/2459/accept.py --packs "$W/packs" \
    --e2e "$W/src/.venv/bin/python" --chat "$W/models/chat.gguf" --embed "$W/models/embed.gguf" < /dev/null
done_with $?
