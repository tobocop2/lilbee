"""One loss of the model servers costs one build, and every request waits for that build."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from lilbee.core.config import active_config, cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole
from tests.test_fleet_provider import _fake_client, _fake_launch

EMBED = WorkerRole.EMBED
CHAT = WorkerRole.CHAT
VISION = WorkerRole.VISION
_WAIT_S = 10.0
# How long a request gets to end a wait that it must not end.
_STILL_WAITING_S = 0.2
_NO_EMBED_SERVER = r"^No embed model server is running"


class _Fleet:
    """A provider with one server per build; each build can hold, fail, die or find nothing."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, role: WorkerRole = EMBED) -> None:
        self.role, self.builds = role, 0
        self.dead: set[str] = set()
        self.find = True
        self.error: ProviderError | None = None
        self.on_build: Callable[[], object] = lambda: None
        self.after_build: Callable[[], object] = lambda: None
        monkeypatch.setattr(prov_mod, "LlamaServerClient", self._client)
        self.provider = FleetProvider()
        monkeypatch.setattr(self.provider, "_engines", lambda: dict.fromkeys(WorkerRole, LLAMA))
        monkeypatch.setattr(self.provider, "_acquire_engine", self._acquire)
        self.client()

    def _client(self, endpoint: str, _model: str, **_kw: object) -> MagicMock:
        client = _fake_client()
        client.sent.side_effect = lambda request: str(request.url).startswith(f"{endpoint}/")

        def embed(*_args: object, **_kwargs: object) -> list[list[float]]:
            if endpoint in self.dead:
                request = httpx.Request("POST", f"{endpoint}/v1/embeddings")
                raise httpx.ConnectError("refused", request=request)
            return [[1.0]]

        client.embed.side_effect = embed
        return client

    def _acquire(self, _root: Path) -> bool:
        self.builds += 1
        endpoint = self.url
        self.on_build()
        if self.error is not None:
            raise self.error
        if not self.find:
            return False
        swap = MagicMock(running=True, log_path=Path("/engine/logs/llama-swap-fake.log"))
        swap.endpoint.return_value = endpoint
        swap.is_live.return_value = True
        with self.provider._lock:
            self.provider._adopt_group(SwapGroup(self.role.value), swap, [_fake_launch(self.role)])
        self.after_build()
        return True

    @property
    def url(self) -> str:
        """The address of the server that the latest build started."""
        return f"http://127.0.0.1:{self.builds}"

    def client(self) -> object:
        return self.provider._require_clients(self.role)[0]

    def kill(self) -> None:
        self.dead.add(self.url)

    def lose_once(self, error: Exception | None = None, role: WorkerRole | None = None) -> str:
        """A request that fails on its first try and answers on the second."""
        errors = [error or httpx.ConnectError("connection lost")]

        def call() -> str:
            if errors:
                raise errors.pop()
            return "answered"

        return self.provider._with_rediscover(call, role=role or self.role)

    def settle(self) -> None:
        with self.provider._lock:
            work = self.provider._fleet_work
        if work is not None:
            assert work.wait(_WAIT_S)


class _Request:
    """One call on its own thread, with its result or its error."""

    def __init__(self, call: Callable[[], object]) -> None:
        self.result: object = None
        self.error: BaseException | None = None
        self._call = call
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.result = self._call()
        except BaseException as exc:
            self.error = exc

    def join(self, seconds: float = _WAIT_S) -> _Request:
        self.thread.join(seconds)
        assert not self.thread.is_alive()
        return self


def _embed(fleet: _Fleet) -> _Request:
    return _Request(lambda: fleet.provider.embed(["a"]))


class _Held:
    """A build that waits inside the acquisition until the test lets it go on."""

    def __init__(self, fleet: _Fleet) -> None:
        self.started, self.go = threading.Event(), threading.Event()
        fleet.on_build = self._hold

    def _hold(self) -> None:
        self.started.set()
        assert self.go.wait(_WAIT_S)


def test_a_request_past_its_fleet_check_gets_one_build_after_a_failed_search(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    real, fired = fleet.provider._ensure_fleet, []
    asker = threading.current_thread()

    def ensure(*args: object, **kwargs: object) -> bool:
        up = real(*args, **kwargs)
        if threading.current_thread() is asker and not fired:
            fired.append(True)
            fleet.kill()
            fleet.find = False
            _embed(fleet).join()
            fleet.settle()
            fleet.find = True
        return up

    monkeypatch.setattr(fleet.provider, "_ensure_fleet", ensure)
    assert fleet.provider.embed(["asker"]) == [[1.0]]
    assert fleet.builds == 3


@pytest.mark.parametrize("losses", [12, 36])
def test_servers_that_keep_dying_do_not_hold_a_waiting_request(monkeypatch, losses: int) -> None:
    """Each server dies at once while requests arrive; no wait grows with the losses."""
    fleet = _Fleet(monkeypatch)
    fleet.kill()
    most_builds_waited = 8
    spans: list[int] = []
    requests: list[_Request] = []

    def ask() -> None:
        before = fleet.builds
        try:
            fleet.provider.embed(["a"])
        except ProviderError:
            pass
        finally:
            spans.append(fleet.builds - before)

    def dies() -> None:
        fleet.kill()
        if fleet.builds <= losses:
            requests.extend(_Request(ask) for _ in range(3))

    fleet.on_build, fleet.after_build = lambda: time.sleep(0.1), dies
    requests.append(_Request(ask))
    deadline = time.monotonic() + 6 * _WAIT_S
    while fleet.builds <= losses and time.monotonic() < deadline:
        time.sleep(0.05)
    for request in list(requests):
        request.join(3 * _WAIT_S)
    assert fleet.builds > losses
    assert len(spans) >= losses
    assert max(spans) <= most_builds_waited


def test_requests_that_wait_for_a_failed_search_do_not_search_again(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.kill()
    fleet.find = False
    search = _Held(fleet)
    requests = [_embed(fleet)]
    assert search.started.wait(_WAIT_S)
    requests += [_embed(fleet) for _ in range(5)]
    for request in requests:
        request.thread.join(_STILL_WAITING_S / len(requests))
        assert request.thread.is_alive()
    search.go.set()
    for request in requests:
        assert isinstance(request.join().error, ProviderError)
    assert fleet.builds == 2


@pytest.mark.parametrize("found", [True, False], ids=["found", "none"])
def test_requests_that_fail_together_share_one_search(monkeypatch, found: bool) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.kill()
    fleet.find = found
    fleet.on_build = lambda: time.sleep(0.3)
    together = threading.Barrier(6)
    client = fleet.client()
    real, met = client.embed.side_effect, []  # type: ignore[attr-defined]

    def fail_together(*args: object, **kwargs: object) -> object:
        if len(met) < together.parties:
            met.append(True)
            together.wait(_WAIT_S)
        return real(*args, **kwargs)

    client.embed.side_effect = fail_together  # type: ignore[attr-defined]
    requests = [_embed(fleet) for _ in range(together.parties)]
    assert [request.join().error is None for request in requests] == [found] * together.parties
    # After a search that finds none, each request that lost its server can build once more.
    assert fleet.builds <= (2 if found else 1 + together.parties)


def test_a_request_that_loses_the_server_of_its_own_build_waits_for_the_next(monkeypatch) -> None:
    """The first search finds none; the server of the request's own build dies before its read."""
    fleet = _Fleet(monkeypatch)
    real, checks = fleet.provider._ensure_fleet, []
    asker = threading.current_thread()
    searching = threading.Event()

    def slow_search() -> None:
        searching.set()
        time.sleep(0.5)

    def ensure(*args: object, **kwargs: object) -> bool:
        up = real(*args, **kwargs)
        if threading.current_thread() is not asker:
            return up
        checks.append(up)
        if len(checks) == 1:
            fleet.kill()
            fleet.find = False
            _embed(fleet).join()
            fleet.settle()
            fleet.find = True
        elif len(checks) == 2:
            fleet.kill()
            fleet.on_build = slow_search
            _embed(fleet)
            assert searching.wait(_WAIT_S)
        return up

    monkeypatch.setattr(fleet.provider, "_ensure_fleet", ensure)
    assert fleet.provider.embed(["asker"]) == [[1.0]]
    assert len(checks) >= 2


def test_a_vision_page_past_its_fleet_check_waits_for_the_running_search(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch, VISION)
    old = fleet.client()
    search = _Held(fleet)
    loser = _Request(fleet.lose_once)
    assert search.started.wait(_WAIT_S)
    page = _Request(lambda: fleet.provider._await_vision_clients(None, time.monotonic() + _WAIT_S))
    page.thread.join(_STILL_WAITING_S)
    assert page.thread.is_alive()
    search.go.set()
    assert page.join().error is None
    assert loser.join().result == "answered"
    assert fleet.client() is not old


def test_a_vision_page_waits_for_a_build_whose_thread_has_not_run_yet(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch, VISION)
    real, started, go = fleet.provider._run_fleet_work, threading.Event(), threading.Event()

    def late_work() -> None:
        started.set()
        assert go.wait(_WAIT_S)
        real()

    monkeypatch.setattr(fleet.provider, "_run_fleet_work", late_work)
    loser = _Request(fleet.lose_once)
    assert started.wait(_WAIT_S)
    page = _Request(lambda: fleet.provider._await_vision_clients(None, time.monotonic() + _WAIT_S))
    page.thread.join(_STILL_WAITING_S)
    assert page.thread.is_alive()
    go.set()
    assert page.join().error is None
    assert loser.join().result == "answered"


def test_a_request_during_the_search_reads_no_clients_as_an_empty_pool(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    pool = fleet.provider._live_pool(EMBED)
    seen: list[list[object]] = []

    def read() -> None:
        with fleet.provider._lock:
            seen.append(list(pool.read()))

    fleet.on_build = read
    assert fleet.lose_once() == "answered"
    assert seen == [[]]


def test_a_rebuild_that_brings_no_client_ends_with_the_plain_error(monkeypatch) -> None:
    """The one rebuild of a dead group brings nothing for the role: the plain error, no crash."""
    fleet = _Fleet(monkeypatch)
    provider = fleet.provider
    with provider._lock:
        provider._clients.pop(EMBED)
        provider._swaps[SwapGroup.EMBED].is_live.return_value = False  # type: ignore[attr-defined]
    monkeypatch.setattr(provider, "_rebuild_role", lambda _role: None)
    with pytest.raises(ProviderError, match=_NO_EMBED_SERVER):
        provider._require_clients(EMBED)


def test_the_build_after_a_loss_plans_on_the_settings_read_before_the_drop(monkeypatch) -> None:
    """The settings file is read while the lost fleet is still up, so the one build sees it."""
    fleet = _Fleet(monkeypatch)
    old, new = cfg.chunk_size, cfg.chunk_size // 2
    monkeypatch.setattr(cfg, "chunk_size", old)
    at_the_read: list[tuple[bool, int]] = []
    planned: list[int] = []

    def read_the_file() -> None:
        with fleet.provider._lock:
            at_the_read.append((bool(fleet.provider._swaps), fleet.builds))
        cfg.chunk_size = new

    fleet.provider._config_refresh = read_the_file
    fleet.on_build = lambda: planned.append(active_config().chunk_size)
    assert fleet.lose_once() == "answered"
    assert at_the_read == [(True, 1)]
    assert planned == [new]


@pytest.mark.parametrize("role", [EMBED, CHAT, WorkerRole.RERANK])
def test_a_request_during_the_search_gets_the_new_server(monkeypatch, role: WorkerRole) -> None:
    fleet = _Fleet(monkeypatch, role)
    old = fleet.client()
    search = _Held(fleet)
    loser = _Request(fleet.lose_once)
    assert search.started.wait(_WAIT_S)
    request = _Request(fleet.client)
    request.thread.join(_STILL_WAITING_S)
    assert request.thread.is_alive()
    search.go.set()
    assert request.join().result is fleet.client()
    assert request.result is not old
    assert loser.join().result == "answered"
    assert fleet.builds == 2


@pytest.mark.parametrize("named", ["request", "cause", "none"])
def test_a_late_failure_on_a_replaced_server_only_retries(monkeypatch, named: str) -> None:
    """The error names its request itself, through its cause, or not at all."""
    fleet = _Fleet(monkeypatch)
    request = httpx.Request("POST", f"{fleet.url}/v1/embeddings")
    error: Exception = httpx.ConnectError("refused", request=None if named == "none" else request)
    if named == "cause":
        cause, error = error, ProviderError("down", kind=ProviderErrorKind.CONNECTION)
        error.__cause__ = cause
    asked, replaced = threading.Event(), threading.Event()

    def fail_late() -> str:
        if not asked.is_set():
            asked.set()
            assert replaced.wait(_WAIT_S)
            raise error
        return "answered"

    late = _Request(lambda: fleet.provider._with_rediscover(fail_late, role=EMBED))
    assert asked.wait(_WAIT_S)
    fleet.lose_once()
    new = fleet.client()
    replaced.set()
    assert late.join().result == "answered"
    assert fleet.client() is new
    assert fleet.builds == 2


def test_a_call_that_loses_a_server_started_during_it_starts_one_more_build(monkeypatch) -> None:
    """The error reaches the caller as the cause of a provider error."""
    fleet = _Fleet(monkeypatch)
    tries: list[str] = []

    def call() -> str:
        tries.append(fleet.url)
        if len(tries) == 1:
            fleet.lose_once()
            request = httpx.Request("POST", f"{fleet.url}/v1/embeddings")
            error = ProviderError("down", kind=ProviderErrorKind.CONNECTION)
            raise error from httpx.ConnectError("refused", request=request)
        return "answered"

    assert fleet.provider._with_rediscover(call, role=EMBED) == "answered"
    assert len(set(tries)) == 2
    assert fleet.builds == 3


def test_a_failure_on_the_new_server_starts_one_more_build(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.lose_once()
    request = httpx.Request("POST", f"{fleet.url}/v1/embeddings")
    assert fleet.lose_once(httpx.ConnectError("refused", request=request)) == "answered"
    assert fleet.builds == 3


def test_an_error_with_no_request_behind_it_replaces_the_fleet_it_was_asked_on(
    monkeypatch,
) -> None:
    fleet = _Fleet(monkeypatch)
    error = ProviderError("down", kind=ProviderErrorKind.CONNECTION)
    assert fleet.lose_once(error) == "answered"
    assert fleet.builds == 2


def test_a_failure_of_a_role_with_no_server_replaces_the_fleet(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch, CHAT)
    assert fleet.lose_once(role=EMBED) == "answered"
    assert fleet.builds == 2


def test_a_search_that_finds_no_server_gives_the_plain_error_after_one_build(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.find = False
    with pytest.raises(ProviderError, match=_NO_EMBED_SERVER):
        fleet.lose_once()
    assert fleet.builds == 2
    fleet.find = True
    assert fleet.client()
    assert fleet.builds == 3


def test_a_search_that_raises_gives_its_own_error(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.error = ProviderError("engine refused")
    with pytest.raises(ProviderError, match="engine refused"):
        fleet.lose_once()
    assert fleet.builds == 2
    assert fleet.provider._reload_owed == frozenset()


def test_a_request_waits_no_longer_than_the_fleet_limit_for_a_slow_search(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    old = fleet.client()
    search = _Held(fleet)
    monkeypatch.setattr(prov_mod, "_FLEET_WAIT_S", 0.05)
    with pytest.raises(ProviderError, match="still starting") as raised:
        fleet.lose_once()
    assert raised.value.kind is ProviderErrorKind.STARTING
    # The search goes on without the request, and the next request gets the new server.
    search.go.set()
    fleet.settle()
    assert fleet.client() is not old
    assert fleet.builds == 2


def test_a_server_stop_ends_the_wait_for_the_search(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    search = _Held(fleet)
    loser = _Request(fleet.lose_once)
    assert search.started.wait(_WAIT_S)
    fleet.provider.stop_waiting()
    error = loser.join().error
    search.go.set()
    fleet.settle()
    assert isinstance(error, ProviderError)
    assert error.kind is ProviderErrorKind.STARTING


def test_a_request_that_fails_after_a_shutdown_starts_no_build(monkeypatch) -> None:
    fleet = _Fleet(monkeypatch)
    with fleet.provider._lock:
        fleet.provider._shut_down = True
    assert fleet.lose_once() == "answered"
    assert fleet.builds == 1


def test_a_lost_fleet_forgets_its_load_failures_and_memory_reading_before_the_build(
    monkeypatch,
) -> None:
    fleet = _Fleet(monkeypatch)
    fleet.provider._warm_errors[EMBED] = ProviderError("unknown model architecture")
    order: list[str] = []
    monkeypatch.setattr(planning_mod, "clear_plan_probe", lambda: order.append("cleared"))
    fleet.on_build = lambda: order.append("build")
    fleet.lose_once()
    assert order == ["cleared", "build"]
    assert fleet.provider._warm_errors == {}
