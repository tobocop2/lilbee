"""Plan the chat launch of one cell and print the decision as one marked JSON line.

observe.py runs this file by path in a clean child process. The arguments are the chat model,
the usable VRAM fraction, the context target, ``embed`` or ``none`` for the embedding model,
and a context override or ``none``.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from lilbee.core.config import cfg
from lilbee.providers import engine_params
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.roles import ROLE_REGISTRY, WorkerRole

PLAN_MARKER = "<<<PLAN>>>"
_ABSENT_EMBEDDING = "__absent__/__absent__.gguf"


def decide(argv: list[str]) -> dict[str, Any]:
    """The planner's decision for the cell that *argv* names."""
    cfg.chat_model = argv[0]
    cfg.usable_vram_fraction = float(argv[1])
    cfg.chat_n_ctx_target = int(argv[2])
    if argv[3] == "none":
        cfg.embedding_model = _ABSENT_EMBEDDING
    if argv[4] != "none":
        cfg.num_ctx = int(argv[4])
    plan = planning.plan_all_launches(engines=dict.fromkeys(ROLE_REGISTRY, LLAMA))
    chat = next((launch for launch in plan.launches if launch.role is WorkerRole.CHAT), None)
    devices = planning.resolve_devices(LLAMA.binary(), LLAMA)
    out: dict[str, Any] = {
        "refusal": plan.refused_roles.get(WorkerRole.CHAT),
        "min_usable_ctx": engine_params.min_usable_chat_ctx(),
        "total_free_bytes": sum(d.free_bytes for d in devices),
        "device_count": len(devices),
        "planned": chat is not None,
    }
    if chat is not None:
        out.update(
            ctx=chat.ctx,
            slots=chat.slots,
            argv=list(chat.argv),
            env=chat.env_overrides,
            est_by_device=dict(chat.est_vram_by_device),
            weights_bytes=chat.weights_bytes,
        )
    return out


if __name__ == "__main__":  # pragma: no cover - process entry glue
    print(PLAN_MARKER + json.dumps(decide(sys.argv[1:])))
