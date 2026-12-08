"""The TUI ends within a bound when the quit key comes while a model warm-up waits on an engine."""

from __future__ import annotations

import threading
import time

import pytest

from conftest import make_mock_services
from lilbee.app.services import reset_services_on_exit, set_services
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from tests._async_wait import wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests._silent_server import SilentServer

_QUIT_BOUND_S = 15.0


@pytest.mark.parametrize(
    ("role", "engine"),
    [(WorkerRole.EMBED, LLAMA), (WorkerRole.RERANK, TEI)],
    ids=["embed", "rerank"],
)
async def test_a_quit_during_a_stalled_warm_ends_the_exit_teardown(
    monkeypatch: pytest.MonkeyPatch, role: WorkerRole, engine: EngineAdapter
) -> None:
    """The exit teardown returns within the bound while the warm request has no answer."""
    server = SilentServer()
    client = LlamaServerClient(
        server.url, "warm-m", timeout=120.0, profile=engine.request_profile(role)
    )
    provider = FleetProvider()
    provider._clients = {role: [client]}
    monkeypatch.setattr(provider, "_release_engines", lambda: None)
    with provider._lock:
        provider._start_warm("fleet-warm-up", lambda: provider._warm_role_clients(role, [client]))
    set_services(make_mock_services(provider=provider))
    teardown = threading.Thread(target=reset_services_on_exit, daemon=True)
    try:
        async with LilbeeAppHost().run_test() as pilot:
            assert await wait_until(pilot, server.received_one.is_set, timeout=10.0)
            await pilot.app.action_quit()
            started = time.monotonic()
            teardown.start()
            teardown.join(timeout=_QUIT_BOUND_S)
            took = time.monotonic() - started
        assert not teardown.is_alive(), f"the exit teardown still waits after {took:.1f}s"
        warm = provider._warm_thread
        assert warm is not None
        warm.join(timeout=_QUIT_BOUND_S)
        assert not warm.is_alive(), "the warm thread outlived the exit"
    finally:
        client.close()
        server.close()
        set_services(None)
