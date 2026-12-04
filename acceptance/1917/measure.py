"""Measure how far OpenVINO vectors and rerank scores sit from llama.cpp's, on one host.

Both packs are the llama.cpp 1.12032.1 build. The reference is the llama.cpp CPU pack, the
engine that serves embed and rerank today. Output: one JSON file and SUMMARY lines.
Run: python3 measure.py <work dir> <canary.py of the lilbee tree> <out json>
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PACKS = {
    "cpu": "https://github.com/tobocop2/lilbee-engine-packs/releases/download/engine-packs-20261121-llama/lilbee_engine_llama_cpp-1.12032.1-3.cpu-py3-none-manylinux_2_34_x86_64.whl",
    "openvino": "https://github.com/tobocop2/lilbee-engine-packs/releases/download/engine-packs-20261130-openvino/lilbee_engine_llama_cpp-1.12032.1-1.openvino-py3-none-manylinux_2_34_x86_64.whl",
}
MODELS = {
    "embed_q8": (
        "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf",
        "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
    ),
    "embed_f16": (
        "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-f16.gguf",
        None,
    ),
    "bge_q8": (
        "https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q8_0.gguf",
        None,
    ),
    "bge_q4": (
        "https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf/resolve/main/bge-small-en-v1.5-q4_k_m.gguf",
        None,
    ),
    "rerank_q8": (
        "https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-Q8_0.gguf",
        "a43c7c9b11a4c1517e5bf95151960e1621d1b72f7a493364b01e386cf1aaa1d3",
    ),
}
PORT = 18917

RERANK_SETS = [
    (
        "How does photosynthesis make sugar?",
        [
            "Photosynthesis converts carbon dioxide and water into glucose using sunlight.",
            "Plants take in light and build sugars from air and water.",
            "The stock market fell sharply on Tuesday.",
            "Glucose is a simple sugar with the formula C6H12O6.",
            "A binary search halves the list at each step.",
            "Leaves are green because of chlorophyll.",
            "The train to Madrid leaves at nine.",
            "Cats sleep for most of the day.",
        ],
    ),
    (
        "Which function finds a value in a sorted list?",
        [
            "def binary_search(items, target): return bisect.bisect_left(items, target)",
            "A sorted list lets you find a value in logarithmic time.",
            "Invoice 4471: 3 units at $19.99.",
            "The river bank was quiet in the evening.",
            "Use bisect to insert into a sorted list.",
            "Photosynthesis needs light.",
            "Sorting algorithms include quicksort and mergesort.",
            "Tokyo cherry trees bloom in spring.",
        ],
    ),
    (
        "Wann ist die Bibliothek geoeffnet?",
        [
            "La bibliotheque municipale ouvre ses portes a neuf heures chaque matin.",
            "The library opens at nine every morning.",
            "Der Bundestag verabschiedete ein neues Gesetz.",
            "Die Bibliothek ist von neun bis siebzehn Uhr geoeffnet.",
            "Moscow is the largest city in Russia.",
            "Cairo lies on the banks of the Nile.",
            "Bring your library card.",
            "Das Wetter ist heute schoen.",
        ],
    ),
    (
        "How long does the fast train take from Madrid to Barcelona?",
        [
            "El tren de alta velocidad conecta Madrid con Barcelona en menos de tres horas.",
            "The high speed train covers the route in under three hours.",
            "Barcelona is known for its architecture.",
            "Flights between the two cities take about an hour.",
            "Invoice 4471 is due on 2026-11-30.",
            "The quick brown fox jumps over the lazy dog.",
            "Madrid is the capital of Spain.",
            "Bananas are rich in potassium.",
        ],
    ),
]


def canary_texts(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else None
        if target is not None and getattr(target, "id", "") == "CANARY_TEXTS":
            return list(ast.literal_eval(node.value))
    raise SystemExit("CANARY_TEXTS not found")


def generated_texts(count: int) -> list[str]:
    rng = random.Random(1917)
    subjects = ["The committee", "A small robot", "Our database", "The old bridge", "She", "A farmer"]
    verbs = ["reviewed", "repaired", "indexed", "crossed", "described", "planted"]
    objects = ["the annual budget", "a broken sensor", "ten thousand records", "the northern valley", "an unusual pattern", "new apple trees"]
    tails = ["before noon.", "after a long delay.", "without any help.", "in the rain.", "twice a week.", "for the first time."]
    out = []
    for i in range(count):
        parts = [rng.choice(subjects), rng.choice(verbs), rng.choice(objects), rng.choice(tails)]
        text = " ".join(parts)
        out.append(" ".join([text] * (1 + i % 4)))
    return out


def log(msg: str) -> None:
    print(msg, flush=True)


def fetch(url: str, dest: Path, sha: str | None) -> None:
    if not dest.exists():
        subprocess.run(["curl", "-fL", "--retry", "5", "--retry-delay", "5", "-o", str(dest), url], check=True)
    if sha:
        digest = hashlib.sha256(dest.read_bytes()).hexdigest() if dest.stat().st_size < 3 * 2**30 else ""
        log(f"sha256 {dest.name} ok={digest == sha}")
        if digest != sha:
            raise SystemExit(f"checksum mismatch for {dest.name}")


def unpack(wheel: Path, into: Path) -> Path:
    if not into.exists():
        with zipfile.ZipFile(wheel) as z:
            z.extractall(into)
    found = [p for p in into.rglob("llama-server") if p.is_file()]
    if not found:
        raise SystemExit(f"no llama-server in {wheel.name}")
    for p in into.rglob("*"):
        if p.is_file() and (p.parent.name in ("bin",) or p.name == "llama-server"):
            p.chmod(0o755)
    return found[0]


class Server:
    def __init__(self, binary: Path, model: Path, extra: list[str], env: dict[str, str]) -> None:
        libs = [str(binary.parent), str(binary.parent.parent / "lib")]
        full = dict(os.environ)
        full.update(env)
        full["LD_LIBRARY_PATH"] = ":".join(libs + [full.get("LD_LIBRARY_PATH", "")])
        cmd = [str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(PORT), "-c", "4096", *extra]
        self.log_path = Path(f"/home/jobs/b-design-1917/out/server-{binary.parent.parent.name}-{int(time.time())}.log")
        self.fh = self.log_path.open("w")
        self.proc = subprocess.Popen(cmd, env=full, stdout=self.fh, stderr=subprocess.STDOUT, start_new_session=True)
        self.cmd = cmd

    def wait(self, seconds: int = 600) -> bool:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(2)
        return False

    def stop(self) -> None:
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.fh.close()

    def tail(self) -> str:
        lines = self.log_path.read_text(errors="replace").splitlines()
        return "\n".join(lines[-12:])


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        data = post("/v1/embeddings", {"input": t, "model": "x"})
        out.append(data["data"][0]["embedding"])
    return out


def rerank(query: str, docs: list[str]) -> list[float]:
    data = post("/v1/rerank", {"query": query, "documents": docs, "model": "x"})
    scores = [0.0] * len(docs)
    for r in data["results"]:
        scores[r["index"]] = r["relevance_score"]
    return scores


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def run(name: str, binary: Path, model: Path, extra: list[str], env: dict[str, str], task) -> dict:
    srv = Server(binary, model, extra, env)
    try:
        if not srv.wait():
            log(f"RUN {name} FAILED to start; tail:\n{srv.tail()}")
            return {"error": "no start", "tail": srv.tail()}
        try:
            result = task()
        except Exception as exc:  # the run records the fault, never hides it
            log(f"RUN {name} request fault: {exc!r}")
            return {"error": repr(exc), "tail": srv.tail()}
        log(f"RUN {name} ok")
        return {"result": result}
    finally:
        srv.stop()


def main() -> None:
    work, canary, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    bins = {}
    for key, url in PACKS.items():
        whl = work / url.rsplit("/", 1)[1]
        fetch(url, whl, None)
        bins[key] = unpack(whl, work / f"pack-{key}")
        log(f"binary {key} {bins[key]}")
    models = {}
    for key, (url, sha) in MODELS.items():
        models[key] = work / url.rsplit("/", 1)[1]
        fetch(url, models[key], sha)
    canaries = canary_texts(canary)
    extra_texts = generated_texts(40)
    texts = canaries + extra_texts
    res: dict = {"canary_count": len(canaries), "extra_count": len(extra_texts)}
    emb = ["--embeddings"]
    ov_env = {"GGML_OPENVINO_DEVICE": "CPU"}
    cpu, ov = bins["cpu"], bins["openvino"]
    res["embed_ref_t8"] = run("embed ref t8", cpu, models["embed_q8"], emb + ["--threads", "8"], {}, lambda: embed(texts))
    res["embed_ref_t8_again"] = run("embed ref t8 again", cpu, models["embed_q8"], emb + ["--threads", "8"], {}, lambda: embed(texts))
    res["embed_ref_t1"] = run("embed ref t1", cpu, models["embed_q8"], emb + ["--threads", "1"], {}, lambda: embed(texts))
    res["embed_f16"] = run("embed f16", cpu, models["embed_f16"], emb + ["--threads", "8"], {}, lambda: embed(texts))
    res["embed_ov"] = run("embed ov cpu", ov, models["embed_q8"], emb + ["--threads", "8"], ov_env, lambda: embed(texts))
    rk = ["--embeddings", "--pooling", "rank"]
    sets = RERANK_SETS
    res["rerank_ref_t8"] = run("rerank ref t8", cpu, models["rerank_q8"], rk + ["--threads", "8"], {}, lambda: [rerank(q, d) for q, d in sets])
    res["rerank_ref_t1"] = run("rerank ref t1", cpu, models["rerank_q8"], rk + ["--threads", "1"], {}, lambda: [rerank(q, d) for q, d in sets])
    res["rerank_ov"] = run("rerank ov cpu", ov, models["rerank_q8"], rk + ["--threads", "8"], ov_env, lambda: [rerank(q, d) for q, d in sets])
    res["embed_ov_again"] = run("embed ov again", ov, models["embed_q8"], emb + ["--threads", "8"], ov_env, lambda: embed(texts))
    res["embed_ov_bogus_device"] = run("embed ov bogus device", ov, models["embed_q8"], emb, {"GGML_OPENVINO_DEVICE": "NOSUCH"}, lambda: embed(texts[:2]))
    res["bge_ref"] = run("bge ref", cpu, models["bge_q8"], emb, {}, lambda: embed(texts))
    res["bge_q4"] = run("bge q4", cpu, models["bge_q4"], emb, {}, lambda: embed(texts))
    res["bge_ov"] = run("bge ov cpu", ov, models["bge_q8"], emb, ov_env, lambda: embed(texts))
    res["texts"] = texts
    res["rerank_sets"] = sets
    out.write_text(json.dumps(res))
    summarize(res)


def dist_row(label: str, ref: dict, other: dict, n_canary: int) -> None:
    if "result" not in ref or "result" not in other:
        log(f"SUMMARY {label} unavailable ref={'result' in ref} other={'result' in other}")
        return
    d = [1.0 - cosine(a, b) for a, b in zip(ref["result"], other["result"], strict=True)]
    log(
        f"SUMMARY {label} canary_max={max(d[:n_canary]):.3e} canary_mean={sum(d[:n_canary]) / n_canary:.3e} "
        f"all_max={max(d):.3e} n={len(d)} dim={len(ref['result'][0])}/{len(other['result'][0])}"
    )


def rank_row(label: str, ref: dict, other: dict) -> None:
    if "result" not in ref or "result" not in other:
        log(f"SUMMARY {label} unavailable ref={'result' in ref} other={'result' in other}")
        return
    same_top, same_order, worst = 0, 0, 0.0
    for a, b in zip(ref["result"], other["result"], strict=True):
        order_a = sorted(range(len(a)), key=lambda i: -a[i])
        order_b = sorted(range(len(b)), key=lambda i: -b[i])
        same_top += order_a[0] == order_b[0]
        same_order += order_a == order_b
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b, strict=True)))
    n = len(ref["result"])
    log(f"SUMMARY {label} top1_agree={same_top}/{n} order_agree={same_order}/{n} max_score_gap={worst:.3e}")


def summarize(res: dict) -> None:
    n = res["canary_count"]
    ref = res["embed_ref_t8"]
    dist_row("embed null same-run-twice", ref, res["embed_ref_t8_again"], n)
    dist_row("embed null threads8-vs-1", ref, res["embed_ref_t1"], n)
    dist_row("embed quant q8-vs-f16", ref, res["embed_f16"], n)
    dist_row("embed openvino-vs-ref", ref, res["embed_ov"], n)
    dist_row("embed null openvino-twice", res["embed_ov"], res["embed_ov_again"], n)
    log(f"SUMMARY control bogus device result={'result' in res['embed_ov_bogus_device']} error={res['embed_ov_bogus_device'].get('error')}")
    dist_row("bge encoder q8-vs-q4_k_m", res["bge_ref"], res["bge_q4"], n)
    dist_row("bge encoder openvino-vs-ref", res["bge_ref"], res["bge_ov"], n)
    rr = res["rerank_ref_t8"]
    rank_row("rerank null threads8-vs-1", rr, res["rerank_ref_t1"])
    rank_row("rerank openvino-vs-ref", rr, res["rerank_ov"])
    log("MEASURE-DONE")


if __name__ == "__main__":
    main()
