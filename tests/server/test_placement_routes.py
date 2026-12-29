"""Tests for placement and gpus HTTP routes."""

from __future__ import annotations

from unittest import mock

import pytest

import lilbee.server.handlers as handlers
from lilbee.app.placement import PROBE_FAILED_MESSAGE, GpuInfo, PlacementView, RolePlacementView
from lilbee.core.client_text import for_client
from lilbee.providers.roles import EngineBackend, WorkerRole
from lilbee.server.routes.placement import (
    gpu_stats_stream_route,
    gpus_route,
    placement_clear_route,
    placement_preview_route,
    placement_route,
    placement_set_route,
)
from tests._litestar_test_client import create_test_client

GIB = 1024**3


def _view(manual=False):
    return PlacementView(
        gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A100", 80 * GIB, 72 * GIB),),
        roles=(RolePlacementView(WorkerRole.CHAT, "org/chat.gguf", (0,), None, 1, "llama.cpp"),),
        unplaceable=(),
        manual=manual,
        spec_json=None,
    )


def test_get_placement(monkeypatch):
    async def _placement():
        return _view()

    monkeypatch.setattr(handlers, "placement", _placement)
    with create_test_client([placement_route]) as client:
        r = client.get("/api/placement")
        assert r.status_code == 200
        assert r.json()["gpus"][0]["label"] == "CUDA0"


def test_get_placement_reports_each_roles_charge(monkeypatch):
    view = PlacementView(
        gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A100", 80 * GIB, 72 * GIB),),
        roles=(
            RolePlacementView(
                WorkerRole.CHAT, "org/chat.gguf", (0,), None, 1, "llama.cpp", charge_bytes=7 * GIB
            ),
        ),
        unplaceable=(),
        manual=False,
        spec_json=None,
    )

    async def _placement():
        return view

    monkeypatch.setattr(handlers, "placement", _placement)
    with create_test_client([placement_route]) as client:
        body = client.get("/api/placement").json()
    assert body["roles"][0]["charge_bytes"] == 7 * GIB


def test_the_charge_field_states_its_unit_and_meaning_in_the_schema():
    from lilbee.server.models import RolePlacementResponse

    field = RolePlacementResponse.model_json_schema()["properties"]["charge_bytes"]
    assert "Bytes" in field["description"]
    assert "card memory for a GPU role" in field["description"]
    assert "system memory for a CPU role" in field["description"]
    assert {"type": "null"} in field["anyOf"]


def test_put_refused_on_daemon():
    """PUT placement is refused on the HTTP daemon (restarts the fleet's moved roles)."""
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 409
        assert "CLI" in r.text


def test_delete_refused_on_daemon():
    """DELETE placement is refused on the HTTP daemon (restarts the fleet's moved roles)."""
    with create_test_client([placement_clear_route]) as client:
        r = client.delete("/api/placement")
        assert r.status_code == 409
        assert "CLI" in r.text


def test_placement_routes_require_auth():
    """No placement route is read-only: they all run subprocess device probes."""
    from lilbee.server.auth import authenticates_itself

    assert not authenticates_itself(placement_preview_route.fn)
    assert not authenticates_itself(placement_route.fn)
    assert not authenticates_itself(gpus_route.fn)


def test_preview_provider_error_returns_503(monkeypatch):
    from lilbee.providers.base import ProviderError

    async def boom(spec_json):
        raise for_client(ProviderError("llama-server binary not found"))

    monkeypatch.setattr(handlers, "placement_preview", boom)
    with create_test_client([placement_preview_route]) as client:
        r = client.post("/api/placement/preview", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 503
        assert "llama-server" in r.text


def test_get_placement_provider_error_returns_503(monkeypatch):
    from lilbee.providers.base import ProviderError

    async def boom():
        raise ProviderError("no engine")

    monkeypatch.setattr(handlers, "placement", boom)
    with create_test_client([placement_route]) as client:
        r = client.get("/api/placement")
        assert r.status_code == 503


def test_get_gpus_provider_error_returns_503(monkeypatch):
    from lilbee.providers.base import ProviderError

    async def boom():
        raise ProviderError("no engine")

    monkeypatch.setattr(handlers, "gpus", boom)
    with create_test_client([gpus_route]) as client:
        r = client.get("/api/gpus")
        assert r.status_code == 503


def test_get_placement_os_error_returns_503(monkeypatch):
    async def boom():
        raise OSError("device node unreadable")

    monkeypatch.setattr(handlers, "placement", boom)
    with create_test_client([placement_route]) as client:
        r = client.get("/api/placement")
        assert r.status_code == 503
        assert PROBE_FAILED_MESSAGE in r.text
        assert "device node unreadable" not in r.text


def test_get_gpus_os_error_returns_503(monkeypatch):
    async def boom():
        raise OSError("device node unreadable")

    monkeypatch.setattr(handlers, "gpus", boom)
    with create_test_client([gpus_route]) as client:
        r = client.get("/api/gpus")
        assert r.status_code == 503
        assert PROBE_FAILED_MESSAGE in r.text
        assert "device node unreadable" not in r.text


def test_gpu_stream_os_error_returns_503(monkeypatch):
    def boom():
        raise OSError("device node unreadable")

    monkeypatch.setattr("lilbee.app.placement.get_planned_placement", boom)
    with create_test_client([gpu_stats_stream_route]) as client:
        r = client.get("/api/gpus/stream")
        assert r.status_code == 503
        assert PROBE_FAILED_MESSAGE in r.text
        assert "device node unreadable" not in r.text


def test_preview_unfit_returns_422(monkeypatch):
    from lilbee.providers.fleet.placement_spec import PlacementError

    async def boom(spec_json):
        raise PlacementError("chat needs 70 GiB but device 0 has 40 GiB free")

    monkeypatch.setattr(handlers, "placement_preview", boom)
    with create_test_client([placement_preview_route]) as client:
        r = client.post("/api/placement/preview", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 422
        assert "40 GiB free" in r.text


def test_preview_auto(monkeypatch):
    async def _preview(spec_json):
        return _view()

    monkeypatch.setattr(handlers, "placement_preview", _preview)
    with create_test_client([placement_preview_route]) as client:
        r = client.post("/api/placement/preview", json={})
        assert r.status_code == 200
        assert r.json()["manual"] is False


def test_preview_with_spec(monkeypatch):
    captured = {}

    async def _preview(spec_json):
        captured["json"] = spec_json
        return _view(True)

    monkeypatch.setattr(handlers, "placement_preview", _preview)
    with create_test_client([placement_preview_route]) as client:
        r = client.post("/api/placement/preview", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 200
        assert '"chat"' in captured["json"]


def test_put_refused_regardless_of_body():
    """PUT is refused even with an empty body (refusal precedes validation)."""
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={})
        assert r.status_code == 409


def _enable_http_placement(monkeypatch):
    """Flip the allow_http_placement gate the routes read."""
    from lilbee.server.routes import placement as placement_routes

    monkeypatch.setattr(placement_routes.cfg, "allow_http_placement", True)


def test_put_applies_when_enabled(monkeypatch):
    """With the flag on, PUT applies the spec and returns the new placement."""
    _enable_http_placement(monkeypatch)
    captured = {}

    async def _set(spec_json):
        captured["json"] = spec_json
        return _view(True)

    monkeypatch.setattr(handlers, "placement_set", _set)
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 200
        assert r.json()["manual"] is True
        assert '"chat"' in captured["json"]


def test_put_missing_spec_returns_422_when_enabled(monkeypatch):
    """With the flag on, PUT without a spec is a 422 (clear via DELETE for auto)."""
    _enable_http_placement(monkeypatch)
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={})
        assert r.status_code == 422
        assert r.json()["detail"] == (
            "spec is required to apply placement; send DELETE to /api/placement to clear it."
        )


def test_put_unfit_spec_returns_422_when_enabled(monkeypatch):
    """An infeasible spec surfaces PlacementError as a 422 even with the flag on."""
    from lilbee.providers.fleet.placement_spec import PlacementError

    _enable_http_placement(monkeypatch)

    async def boom(spec_json):
        raise PlacementError("chat needs 70 GiB but device 0 has 40 GiB free")

    monkeypatch.setattr(handlers, "placement_set", boom)
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 422
        assert "40 GiB free" in r.text


def test_put_provider_error_returns_503_when_enabled(monkeypatch):
    """A provider failure while applying surfaces as a 503."""
    from lilbee.providers.base import ProviderError

    _enable_http_placement(monkeypatch)

    async def boom(spec_json):
        raise for_client(ProviderError("llama-server binary not found"))

    monkeypatch.setattr(handlers, "placement_set", boom)
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={"spec": {"chat": {"devices": [0]}}})
        assert r.status_code == 503
        assert "llama-server" in r.text


def test_delete_clears_when_enabled(monkeypatch):
    """With the flag on, DELETE clears placement and returns the auto plan."""
    _enable_http_placement(monkeypatch)

    async def _clear():
        return _view(False)

    monkeypatch.setattr(handlers, "placement_clear", _clear)
    with create_test_client([placement_clear_route]) as client:
        r = client.delete("/api/placement")
        assert r.status_code == 200
        assert r.json()["manual"] is False


def test_delete_provider_error_returns_503_when_enabled(monkeypatch):
    """A provider failure while clearing surfaces as a 503."""
    from lilbee.providers.base import ProviderError

    _enable_http_placement(monkeypatch)

    async def boom():
        raise ProviderError("no engine")

    monkeypatch.setattr(handlers, "placement_clear", boom)
    with create_test_client([placement_clear_route]) as client:
        r = client.delete("/api/placement")
        assert r.status_code == 503


def test_delete_probe_oserror_is_service_unavailable_when_enabled(monkeypatch):
    """DELETE answers a failed GPU probe with the same 503 PUT gives."""
    _enable_http_placement(monkeypatch)

    async def _boom():
        raise PermissionError(13, "Permission denied", "/dev/nvidia0")

    monkeypatch.setattr(handlers, "placement_clear", _boom)
    with create_test_client([placement_clear_route]) as client:
        r = client.delete("/api/placement")
    assert r.status_code == 503
    assert "Could not probe the GPUs" in r.json()["detail"]


def test_delete_input_error_returns_422_when_enabled(monkeypatch):
    """DELETE answers a placement error with the 422 PUT gives."""
    from lilbee.providers.fleet.placement_spec import PlacementError

    _enable_http_placement(monkeypatch)

    async def _boom():
        raise PlacementError("chat needs 70 GiB but device 0 has 40 GiB free")

    monkeypatch.setattr(handlers, "placement_clear", _boom)
    with create_test_client([placement_clear_route]) as client:
        r = client.delete("/api/placement")
    assert r.status_code == 422
    assert "40 GiB free" in r.json()["detail"]


@pytest.mark.parametrize("method", ["put", "delete"])
def test_a_read_only_config_is_not_reported_as_a_probe_failure(method, monkeypatch):
    """A config.toml the owner made read-only answers 503 with the file's own message."""
    from lilbee.core.settings import ReadOnlyConfigError
    from lilbee.server.app import _config_read_only_response

    _enable_http_placement(monkeypatch)
    message = "/data/config.toml is read-only; make it writable and try again"

    async def _boom(*_args):
        raise ReadOnlyConfigError(message)

    handler = "placement_set" if method == "put" else "placement_clear"
    route = placement_set_route if method == "put" else placement_clear_route
    kwargs = {"json": {"spec": {"chat": {"devices": [0]}}}} if method == "put" else {}
    monkeypatch.setattr(handlers, handler, _boom)
    handlers_by_error = {ReadOnlyConfigError: _config_read_only_response}
    with create_test_client([route], exception_handlers=handlers_by_error) as client:
        r = getattr(client, method)("/api/placement", **kwargs)
    assert r.status_code == 503
    assert r.json()["detail"] == "config.toml is read-only; make it writable and try again."


@pytest.mark.parametrize("method", ["put", "delete"])
def test_an_unreadable_config_answers_503_with_the_read_text(method, monkeypatch):
    from lilbee.core.settings import ConfigReadFailedError

    _enable_http_placement(monkeypatch)

    async def _boom(*_args):
        raise ConfigReadFailedError(13, "Permission denied", "/data/config.toml")

    handler = "placement_set" if method == "put" else "placement_clear"
    route = placement_set_route if method == "put" else placement_clear_route
    kwargs = {"json": {"spec": {"chat": {"devices": [0]}}}} if method == "put" else {}
    monkeypatch.setattr(handlers, handler, _boom)
    with create_test_client([route]) as client:
        r = getattr(client, method)("/api/placement", **kwargs)
    assert r.status_code == 503
    assert r.json()["detail"].startswith("Could not read config.toml")


def test_get_gpus(monkeypatch):
    from lilbee.server.models import GpuInfoResponse, GpusResponse

    async def _gpus():
        return GpusResponse(
            gpus=[
                GpuInfoResponse(
                    index=0,
                    backend="CUDA",
                    label="CUDA0",
                    name="A100",
                    total_bytes=80 * GIB,
                    free_bytes=72 * GIB,
                )
            ],
            notice="INSTALL HINT",
        )

    monkeypatch.setattr(handlers, "gpus", _gpus)
    with create_test_client([gpus_route]) as client:
        r = client.get("/api/gpus")
        assert r.status_code == 200
        assert r.json()["gpus"][0]["label"] == "CUDA0"
        assert r.json()["notice"] == "INSTALL HINT"


def test_gpu_stats_stream_provider_error_returns_503(monkeypatch):
    """ProviderError from get_placement() before the stream starts maps to 503."""
    import lilbee.app.placement as placement_mod
    from lilbee.providers.base import ProviderError

    def _boom():
        raise for_client(ProviderError("llama-server binary not found"))

    monkeypatch.setattr(placement_mod, "get_planned_placement", _boom)
    with create_test_client([gpu_stats_stream_route]) as client:
        r = client.get("/api/gpus/stream")
        assert r.status_code == 503
        assert "llama-server" in r.text


def test_gpu_stats_stream_streams_events(monkeypatch):
    """Happy-path: stream route returns SSE events from the generator."""
    import lilbee.app.placement as placement_mod
    from lilbee.app.placement import PlacementView

    view = PlacementView(gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None)

    async def _fake_stream(devices):
        yield 'event: gpu_stats\ndata: {"gpus": []}\n\n'

    monkeypatch.setattr(placement_mod, "get_planned_placement", lambda: view)
    monkeypatch.setattr(handlers, "gpu_stats_stream", _fake_stream)
    with create_test_client([gpu_stats_stream_route]) as client:
        r = client.get("/api/gpus/stream")
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]


def test_gpu_stats_stream_probes_off_the_event_loop(monkeypatch):
    """get_placement spawns subprocess device probes; a wedged driver must not
    stall every other request, so the probe runs in a worker thread."""
    import threading

    import lilbee.app.placement as placement_mod
    from lilbee.app.placement import PlacementView

    view = PlacementView(gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None)
    probe_tid: list[int] = []
    loop_tid: list[int] = []

    def _probe():
        probe_tid.append(threading.get_ident())
        return view

    async def _fake_stream(devices):
        # The generator runs on the event loop, so this is the loop's thread.
        loop_tid.append(threading.get_ident())
        yield "event: gpu_stats\ndata: {}\n\n"

    monkeypatch.setattr(placement_mod, "get_planned_placement", _probe)
    monkeypatch.setattr(handlers, "gpu_stats_stream", _fake_stream)
    with create_test_client([gpu_stats_stream_route]) as client:
        r = client.get("/api/gpus/stream")
        assert r.status_code == 200
    assert probe_tid and loop_tid and probe_tid[0] != loop_tid[0]


def test_probe_oserror_is_service_unavailable_not_unprocessable(monkeypatch):
    """A missing vendor tool is a host fault, not a bad spec.

    FileNotFoundError (no nvidia-smi on PATH) and PermissionError (device node)
    were bundled with PlacementError into a 422, which sends the caller looking
    for a mistake in JSON that is fine.
    """

    async def _boom(_spec):
        raise FileNotFoundError(2, "No such file or directory", "nvidia-smi")

    monkeypatch.setattr(handlers, "placement_preview", _boom)
    with create_test_client([placement_preview_route]) as client:
        r = client.post("/api/placement/preview", json={"spec": None})
    assert r.status_code == 503
    assert "nvidia-smi" in r.text or "probe" in r.text.lower()


def test_put_probe_oserror_is_service_unavailable_when_enabled(monkeypatch):
    """The apply route maps a failed probe the same way preview does."""
    _enable_http_placement(monkeypatch)

    async def _boom(_spec):
        raise PermissionError(13, "Permission denied", "/dev/nvidia0")

    monkeypatch.setattr(handlers, "placement_set", _boom)
    with create_test_client([placement_set_route]) as client:
        r = client.put("/api/placement", json={"spec": {"chat": {"devices": [0]}}})
    assert r.status_code == 503
    assert "probe" in r.text.lower() or "nvidia-smi" in r.text


class TestThePayloadReportsTheEngineBackend:
    """The backend is a field, not something a client reads off ``gpus``."""

    @staticmethod
    def _gpu_less(backend):
        return PlacementView(
            gpus=(),
            roles=(),
            unplaceable=(),
            manual=False,
            spec_json=None,
            engine_backend=backend,
        )

    def _payload(self, monkeypatch, view):
        async def _placement():
            return view

        monkeypatch.setattr(handlers, "placement", _placement)
        with create_test_client([placement_route]) as client:
            response = client.get("/api/placement")
            assert response.status_code == 200
            return response.json()

    def test_a_cpu_host_and_a_failed_probe_are_told_apart(self, monkeypatch):
        """Both send an empty ``gpus`` array. The field is the only thing that differs.

        Inferring the backend from ``gpus`` printed "CPU" for a CUDA host whose
        device enumeration failed, and the bug report then named the wrong machine.
        """
        cpu = self._payload(monkeypatch, self._gpu_less(EngineBackend.CPU))
        unreadable = self._payload(monkeypatch, self._gpu_less(EngineBackend.UNKNOWN))

        assert cpu["gpus"] == unreadable["gpus"] == []
        assert cpu["engine_backend"] == "cpu"
        assert unreadable["engine_backend"] == "unknown"

    def test_a_gpu_host_names_its_backend(self, monkeypatch):
        view = PlacementView(
            gpus=(GpuInfo(0, "CUDA", "CUDA0", "NVIDIA A100", 80 * GIB, 72 * GIB),),
            roles=(),
            unplaceable=(),
            manual=False,
            spec_json=None,
            engine_backend=EngineBackend.CUDA,
        )

        assert self._payload(monkeypatch, view)["engine_backend"] == "cuda"

    def test_an_unset_view_never_claims_cpu(self):
        """The default is the safe answer: no claim, rather than a wrong one.

        The backend is left off the view on purpose, so this reads the field
        default; passing UNKNOWN would have asserted the argument back.
        """
        from lilbee.server.models import PlacementResponse

        view = PlacementView(gpus=(), roles=(), unplaceable=(), manual=False, spec_json=None)

        response = PlacementResponse.from_view(view)

        assert response.engine_backend is EngineBackend.UNKNOWN


class TestPlacementWriteOnAHeldConfigLock:
    """A placement write that cannot take the config lock answers the lock error."""

    @staticmethod
    def _client(route, monkeypatch, tmp_path):
        from lilbee.app import placement as app_placement
        from lilbee.core import settings
        from lilbee.core.security import FileLockUnavailableError
        from lilbee.server.app import _config_locked_response

        _enable_http_placement(monkeypatch)
        monkeypatch.setattr(app_placement.cfg, "data_root", tmp_path)
        monkeypatch.setattr(settings, "_CONFIG_LOCK_TIMEOUT_S", 0.05)
        monkeypatch.setattr(app_placement, "_planning_engines", lambda: mock.MagicMock())
        monkeypatch.setattr(app_placement, "_resolve", lambda *a, **k: mock.MagicMock())
        return create_test_client(
            [route], exception_handlers={FileLockUnavailableError: _config_locked_response}
        )

    @pytest.mark.parametrize("method", ["put", "delete"])
    def test_the_route_answers_the_lock_error(self, method, monkeypatch, tmp_path):
        from lilbee.core.security import file_lock

        route = placement_set_route if method == "put" else placement_clear_route
        kwargs = {"json": {"spec": {"chat": {"devices": [0]}}}} if method == "put" else {}
        with (
            self._client(route, monkeypatch, tmp_path) as client,
            file_lock(tmp_path / "config.toml", 1),
        ):
            r = getattr(client, method)("/api/placement", **kwargs)
        assert r.status_code == 503
        detail = r.json()["detail"]
        assert detail.startswith("Could not write config.toml: another lilbee process")
        assert "Nothing was changed." in detail
        assert "probe" not in detail.lower()

    @pytest.mark.parametrize("method", ["put", "delete"])
    def test_a_disk_full_write_names_the_config(self, method, monkeypatch, tmp_path):
        import errno

        from lilbee.app import placement as app_placement

        def _full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "config.toml"))

        monkeypatch.setattr(app_placement.settings, "update_values", _full)
        monkeypatch.setattr(app_placement.settings, "delete_values", _full)
        route = placement_set_route if method == "put" else placement_clear_route
        kwargs = {"json": {"spec": {"chat": {"devices": [0]}}}} if method == "put" else {}
        with self._client(route, monkeypatch, tmp_path) as client:
            r = getattr(client, method)("/api/placement", **kwargs)
        assert r.status_code == 503
        detail = r.json()["detail"]
        assert detail.startswith("Could not write config.toml: ")
        assert "No space left on device" in detail
        assert "probe" not in detail.lower()
