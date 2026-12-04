"""Print the base facts the acceptance script freezes: the served roles of each engine, and the refusals."""

from __future__ import annotations

import lilbee
from lilbee.app import engine_service
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.roles import WorkerRole

print("lilbee", lilbee.__file__)
for name, adapter in sorted(choice.ADAPTERS.items(), key=lambda kv: str(kv[0])):
    print("served", name.value, sorted(r.value for r in adapter.served_roles))
for name in (EngineName.OPENVINO, EngineName.LLAMA):
    for role in (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK):
        try:
            engine_service._require_serves(name, role, "m.gguf")
            print("require_serves", name.value, role.value, "ok")
        except Exception as exc:
            print("require_serves", name.value, role.value, type(exc).__name__, str(exc)[:200])
