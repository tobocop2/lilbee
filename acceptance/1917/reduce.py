"""Cut measure.json down to the canary vectors and scores that the acceptance script replays.

Run: python3 reduce.py <measure.json> > record.json
"""

from __future__ import annotations

import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
n = data["canary_count"]


def vecs(key: str) -> list[list[float]] | None:
    item = data[key]
    if "result" not in item:
        return None
    return [[float(f"{x:.5g}") for x in v] for v in item["result"][:n]]


record = {
    "head": "23d7e39e752b1ce617848bf8f3de9ba0c41a1d7d",
    "host": "B5 n2d AMD EPYC, openvino pack 1.12032.1-1 on CPU, cpu pack 1.12032.1-3",
    "canary_count": n,
    "texts": data["texts"][:n],
    "embed": {k: vecs(k) for k in ("embed_ref_t8", "embed_ref_t1", "embed_f16", "embed_ov", "embed_ov_again")},
    "bge": {k: vecs(k) for k in ("bge_ref", "bge_q4")},
    "rerank_sets": data["rerank_sets"],
    "rerank_ref": data["rerank_ref_t8"].get("result"),
    "rerank_ov_error": data["rerank_ov"].get("error"),
    "bge_ov_error": data["bge_ov"].get("error"),
    "bogus_device_error": data["embed_ov_bogus_device"].get("error"),
}
json.dump(record, sys.stdout, separators=(",", ":"))
