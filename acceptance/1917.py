"""Acceptance for #1917: OpenVINO serves embed or rerank only after a canary matches llama.cpp.

Run on the build host with the venv of the tree under test:
    PYTHONPATH=<tree>/src python3 acceptance/1917.py --record acceptance/1917/record.json

Every row prints `ROW <id> | expected | observed | PASS|FAIL`. The oracle is pure Python and
shares no code with the product. The recorded vectors come from a measured run (see
acceptance/1917/measure-result.txt). Rows that name the canary seam are red at the base
because the seam does not exist; rows that freeze other behaviour must stay green at the head.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

# The tolerance of the rule: chosen from the measured brackets, see rulings/1917.md.
EMBED_TOLERANCE = 2.5e-3
# The least gap between two reference scores whose order the candidate must keep (conformance floor).
RERANK_GAP = 0.02

SEAM_MODULE = "lilbee.providers.fleet.engines.canary"
SEAM_TOLERANCE_NAME = "ENGINE_CANARY_MAX_DISTANCE"
SEAM_EMBED = "embed_verdict"
SEAM_RERANK = "rerank_verdict"

# Frozen at the base 23d7e39e75 by acceptance/1917/probe-base.py on the build host.
FROZEN_SERVED = {
    "ik_llama.cpp": ["chat", "embed"],
    "lemonade": ["chat", "embed"],
    "llama.cpp": ["chat", "embed", "rerank", "vision"],
    "mistral.rs": ["chat", "embed", "vision"],
    "mlx": ["chat", "embed", "rerank"],
    "openvino": ["chat"],
    "ovms": ["chat", "embed", "rerank", "vision"],
    "tei": ["embed", "rerank"],
}
INDEX_CANARY_DISTANCE = 0.05
INDEX_CANARY_TEXTS = 12


@dataclass
class Row:
    ident: str
    expected: str
    observed: str
    ok: bool


ROWS: list[Row] = []


def row(ident: str, expected: object, observed: object, ok: bool | None = None) -> None:
    good = (expected == observed) if ok is None else ok
    ROWS.append(Row(ident, str(expected), str(observed), bool(good)))


# ---- the oracle: no product code ----


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)


def _clean(vec: list[float]) -> bool:
    return bool(vec) and all(math.isfinite(x) for x in vec) and any(x != 0 for x in vec)


def embed_oracle(ref: list[list[float]], cand: list[list[float]] | None, tol: float) -> tuple[bool, float | None]:
    """Pass when every canary vector sits within *tol* cosine distance of the reference vector."""
    if cand is None or not cand or len(cand) != len(ref):
        return False, None
    if any(len(a) != len(b) for a, b in zip(ref, cand, strict=True)):
        return False, None
    if not all(_clean(v) for v in cand) or not all(_clean(v) for v in ref):
        return False, None
    worst = max(1.0 - _cos(a, b) for a, b in zip(ref, cand, strict=True))
    return worst <= tol, worst


def rerank_oracle(ref: list[float], cand: list[float] | None, gap: float) -> bool:
    """Pass when the candidate keeps the order of every pair the reference separates by more than *gap*."""
    if cand is None or len(cand) != len(ref) or not all(math.isfinite(x) for x in cand):
        return False
    for i in range(len(ref)):
        for j in range(len(ref)):
            if ref[i] - ref[j] > gap and not cand[i] > cand[j]:
                return False
    return True


def rotate(vec: list[float], distance: float, rng: random.Random) -> list[float]:
    """A vector at exactly *distance* cosine distance from *vec* (a turn toward an orthogonal direction)."""
    n = math.sqrt(sum(x * x for x in vec))
    unit = [x / n for x in vec]
    other = [rng.gauss(0, 1) for _ in vec]
    dot = sum(a * b for a, b in zip(other, unit, strict=True))
    ortho = [b - dot * a for a, b in zip(unit, other, strict=True)]
    m = math.sqrt(sum(x * x for x in ortho))
    ortho = [x / m for x in ortho]
    cos = 1.0 - distance
    sin = math.sqrt(max(0.0, 1.0 - cos * cos))
    return [n * (cos * a + sin * b) for a, b in zip(unit, ortho, strict=True)]


# ---- rows from the recorded measurement ----


def measured_rows(rec: dict) -> None:
    emb = rec["embed"]
    ref = emb["embed_ref_t8"]
    pairs = {
        "null threads 8 vs 1": (ref, emb["embed_ref_t1"], True),
        "null openvino twice": (emb["embed_ov"], emb["embed_ov_again"], True),
        "openvino vs llama.cpp (decoder embed, Q8_0)": (ref, emb["embed_ov"], True),
        "llama.cpp F16 vs Q8_0 (benign quant gap)": (ref, emb["embed_f16"], True),
        "encoder bge Q4_K_M vs Q8_0 (a real requant)": (rec["bge"]["bge_ref"], rec["bge"]["bge_q4"], False),
    }
    for label, (a, b, should_pass) in pairs.items():
        ok, dist = embed_oracle(a, b, EMBED_TOLERANCE)
        _, wide = embed_oracle(a, b, 0.05)
        row(f"measured:{label}", "pass" if should_pass else "fail", "pass" if ok else "fail")
        row(f"measured:{label}:distance", "recorded", f"{dist:.3e} (the index canary bound 0.05 would say {'pass' if wide else 'fail'})", True)
    # The index canary bound of 0.05 admits the requant: the reason a tighter bound is chosen.
    _, q4 = embed_oracle(rec["bge"]["bge_ref"], rec["bge"]["bge_q4"], 0.05)
    row("measured:0.05 would admit the Q4_K_M requant", "pass at 0.05", "pass at 0.05" if q4 else "fail at 0.05")
    row("measured:openvino encoder embed answers", "error", rec["bge_ov_error"], rec["bge_ov_error"] is not None)
    row("measured:openvino cross-encoder rerank answers", "error", rec["rerank_ov_error"], rec["rerank_ov_error"] is not None)
    row("measured:control, a missing device does not start", "no start", rec["bogus_device_error"])


# ---- rows from the generator, oracle against the product seam ----


def load_seam() -> object | None:
    try:
        return importlib.import_module(SEAM_MODULE)
    except ImportError:
        return None


def verdict_ok(seam: object, name: str, *args: object) -> bool:
    return bool(getattr(getattr(seam, name)(*args), "ok"))


def generated_rows(rec: dict, seam: object | None) -> None:
    rng = random.Random(1917)
    ref = rec["embed"]["embed_ref_t8"]
    probe = rotate(ref[0], 4e-3, rng)
    got = 1.0 - _cos(ref[0], probe)
    row("oracle:control, a turn of 4e-3 measures 4e-3", "4.000e-03", f"{got:.3e}")
    cases: list[tuple[str, list[list[float]] | None]] = []
    for target in (0.0, 1e-4, 7.3e-4, 1.15e-3, 2.4e-3, 2.6e-3, 4e-3, 8.2e-3, 5e-2, 0.3):
        for seed in range(5):
            idx = rng.randrange(len(ref))
            cand = [list(v) for v in ref]
            if target > 0:
                cand[idx] = rotate(ref[idx], target, rng)
            cases.append((f"one vector turned to distance {target:g} (seed {seed})", cand))
    bad_nan = [list(v) for v in ref]
    bad_nan[3][5] = float("nan")
    bad_zero = [list(v) for v in ref]
    bad_zero[2] = [0.0] * len(ref[2])
    cases += [
        ("no answer from the engine", None),
        ("empty list", []),
        ("one vector missing", [list(v) for v in ref[:-1]]),
        ("wrong width", [v[:-1] for v in ref]),
        ("a NaN in one vector", bad_nan),
        ("one zero vector", bad_zero),
    ]
    for label, cand in cases:
        ok, _ = embed_oracle(ref, cand, EMBED_TOLERANCE)
        expected = "pass" if ok else "fail"
        if seam is None or not hasattr(seam, SEAM_EMBED):
            row(f"embed:{label}", expected, "no canary seam", False)
        else:
            row(f"embed:{label}", expected, "pass" if verdict_ok(seam, SEAM_EMBED, ref, cand) else "fail")
    rr = rec["rerank_ref"]
    for k, scores in enumerate(rr):
        near = list(scores)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        tie_a, tie_b = order[-1], order[-2]
        near[tie_a], near[tie_b] = near[tie_b], near[tie_a]
        top_swap = list(scores)
        top_swap[order[0]], top_swap[order[1]] = top_swap[order[1]], top_swap[order[0]]
        noisy = [x + rng.uniform(-0.005, 0.005) for x in scores]
        nan = list(scores)
        nan[1] = float("nan")
        for label, cand in (
            ("same scores", list(scores)),
            ("noise under the gap", noisy),
            ("swap of the two lowest, a near tie", near),
            ("swap of the top two", top_swap),
            ("all scores equal", [0.0] * len(scores)),
            ("a NaN score", nan),
            ("one score missing", list(scores[:-1])),
            ("no answer from the engine", None),
        ):
            expected = "pass" if rerank_oracle(scores, cand, RERANK_GAP) else "fail"
            if seam is None or not hasattr(seam, SEAM_RERANK):
                row(f"rerank:set {k}:{label}", expected, "no canary seam", False)
            else:
                row(f"rerank:set {k}:{label}", expected, "pass" if verdict_ok(seam, SEAM_RERANK, scores, cand) else "fail")
    if seam is not None and hasattr(seam, SEAM_TOLERANCE_NAME):
        row("seam:tolerance equals the ruling", EMBED_TOLERANCE, getattr(seam, SEAM_TOLERANCE_NAME))
    else:
        row("seam:tolerance equals the ruling", EMBED_TOLERANCE, "no canary seam", False)


# ---- rows against the product tree: what must not change, and what the base does ----


def product_rows() -> None:
    try:
        from lilbee.app import engine_service
        from lilbee.data.store import canary as index_canary
        from lilbee.providers.fleet.engines import choice
        from lilbee.providers.fleet.engines.base import EngineName
        from lilbee.providers.roles import WorkerRole
    except ImportError as exc:
        row("product:imports", "ok", f"ImportError {exc}", False)
        return
    row("keep:engines with a frozen served-role set", len(FROZEN_SERVED), len(choice.ADAPTERS))
    for name, adapter in choice.ADAPTERS.items():
        row(f"keep:{name.value} served roles", FROZEN_SERVED[name.value], sorted(r.value for r in adapter.served_roles))
    row("keep:index canary bound", INDEX_CANARY_DISTANCE, index_canary.CANARY_MAX_DISTANCE)
    row("keep:index canary texts", INDEX_CANARY_TEXTS, len(index_canary.CANARY_TEXTS))
    row("keep:openvino chat accepted", "ok", _requires(engine_service, EngineName.OPENVINO, WorkerRole.CHAT))
    row("keep:llama embed accepted", "ok", _requires(engine_service, EngineName.LLAMA, WorkerRole.EMBED))
    row("keep:llama rerank accepted", "ok", _requires(engine_service, EngineName.LLAMA, WorkerRole.RERANK))
    # At the head these two answer by the canary: accepted after a pass, refused with the measured
    # distance and the tolerance after a fail. At the base both are refused as "does not serve".
    row("base:openvino embed refused as not served", "refused", _requires(engine_service, EngineName.OPENVINO, WorkerRole.EMBED), None)
    row("base:openvino rerank refused as not served", "refused", _requires(engine_service, EngineName.OPENVINO, WorkerRole.RERANK), None)


def _requires(engine_service: object, name: object, role: object) -> str:
    try:
        engine_service._require_serves(name, role, "m.gguf")  # type: ignore[attr-defined]
    except Exception:
        return "refused"
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", required=True)
    args = parser.parse_args()
    rec = json.loads(Path(args.record).read_text(encoding="utf-8"))
    seam = load_seam()
    measured_rows(rec)
    generated_rows(rec, seam)
    product_rows()
    for r in ROWS:
        print(f"ROW {r.ident} | expected {r.expected} | observed {r.observed} | {'PASS' if r.ok else 'FAIL'}")
    passed = sum(r.ok for r in ROWS)
    print(f"SUMMARY rows={len(ROWS)} pass={passed} fail={len(ROWS) - passed}")


if __name__ == "__main__":
    main()
