"""The key that lilbee makes for each router start and sends to the engines that it starts."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import socket
import stat
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pytest_httpserver import HTTPServer

from lilbee.core.client_text import client_text
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import client as client_mod
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet import swap_manager as sm
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engine_key import (
    NO_KEY_OPTION,
    EngineKey,
    KeyOption,
    auth_headers,
    new_key,
    read_key,
)
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.swap_manager import SwapManager, SwapState
from lilbee.providers.roles import WorkerRole
from lilbee.runtime.engine_lock import hold_user_lock
from tests._fleet_engines import engines_for_all_roles

KEY = "test-engine-key"
_BEARER = f"Bearer {KEY}"
_owner_only = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no mode bits; the folder's access list applies"
)


def _launch(role: WorkerRole = WorkerRole.CHAT) -> InstanceLaunch:
    return InstanceLaunch(role=role, argv=["/bin/server"], env_overrides={}, model=f"{role}-model")


_PROFILE = LLAMA.request_profile(WorkerRole.EMBED)


class _Probe:
    """The shared probe client: it answers like a router and records each Authorization header."""

    def __init__(self, status: int = 200) -> None:
        self.sent: list[tuple[str, str | None]] = []
        self.status = status

    def _answer(self, url: str, headers: dict[str, str]) -> httpx.Response:
        self.sent.append((url.partition("/")[2].rpartition("/")[2], headers.get("Authorization")))
        return httpx.Response(self.status, json={"running": []})

    def get(
        self, url: str, *, timeout: object, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        return self._answer(url, headers or {})

    post = get


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> _Probe:
    fake = _Probe()
    monkeypatch.setattr(sm, "_probe_client", lambda: fake)
    return fake


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch, probe: _Probe) -> list[list[str]]:
    """The argv of each router that a start spawns; no process runs."""
    argvs: list[list[str]] = []
    proc = SimpleNamespace(pid=4321, poll=lambda: None)

    def spawn(argv: list[str], *_a: object, **_k: object) -> object:
        argvs.append(argv)
        return proc

    monkeypatch.setattr(sm, "resolve_llama_swap", lambda: Path("/fake/llama-swap"))
    monkeypatch.setattr(sm, "spawn_bound_child", spawn)
    monkeypatch.setattr(sm, "_stop_own_fleet", lambda cfg, ports: None)
    monkeypatch.setattr(sm, "_terminate_proc_group", lambda proc: None)
    return argvs


def _started(tmp_path: Path, engine: Any = LLAMA) -> SwapManager:
    swap = SwapManager(tmp_path, SwapGroup.CHAT)
    swap.start([_launch()], engines=engines_for_all_roles(engine))
    return swap


def _state(tmp_path: Path) -> dict[str, Any]:
    (path,) = tmp_path.glob("llama-swap*.state*")
    return json.loads(path.read_text(encoding="utf-8"))


def _config(tmp_path: Path) -> dict[str, Any]:
    (path,) = tmp_path.glob("llama-swap-*.json")
    return json.loads(path.read_text(encoding="utf-8"))


class TestKey:
    def test_each_key_is_new_and_reads_back(self) -> None:
        keys = {new_key() for _ in range(50)}
        assert len(keys) == 50
        assert all(len(key) >= 43 and read_key(key) == key for key in keys)

    @pytest.mark.parametrize("raw", [None, "", 5, ["k"], {"k": 1}, "a b", "a\nb", "k\xe9y", True])
    def test_a_value_that_is_no_key_reads_as_none(self, raw: object) -> None:
        assert read_key(raw) is None

    def test_the_header_carries_the_key_and_no_key_sends_no_header(self) -> None:
        assert auth_headers(KEY) == {"Authorization": _BEARER}
        assert auth_headers(None) == {}

    def test_an_option_names_a_file_or_a_variable_and_never_the_key_in_argv(self) -> None:
        file = Path("/k")
        by_file, by_env = KeyOption(flag="--api-key-file"), KeyOption(env="API_KEY")
        assert (by_file.argv(file), by_file.environ(KEY)) == (["--api-key-file", str(file)], {})
        assert (by_env.argv(file), by_env.environ(KEY)) == ([], {"API_KEY": KEY})
        assert (NO_KEY_OPTION.argv(file), NO_KEY_OPTION.environ(KEY)) == ([], {})

    def test_the_text_of_the_key_records_does_not_show_the_key(self) -> None:
        assert KEY not in repr(EngineKey(KEY, Path("/k"), {}))
        assert KEY not in repr(SwapState(pid=1, pgid=None, api_key=KEY))

    def test_only_mistral_has_no_key_option_and_only_it_has_a_port_list(self) -> None:
        keyless = {name for name, engine in ADAPTERS.items() if engine.key_option == NO_KEY_OPTION}
        listed = {name for name, engine in ADAPTERS.items() if engine.port_choices}
        assert keyless == listed == {MISTRAL.name}


class TestStart:
    def test_the_router_the_engine_and_the_record_get_the_key_of_the_start(
        self, tmp_path: Path, spawned: list[list[str]], probe: _Probe
    ) -> None:
        swap = _started(tmp_path)
        key = swap.api_key
        assert key is not None
        assert _config(tmp_path)["apiKeys"] == [key]
        assert _state(tmp_path)["api_key"] == key
        (key_file,) = tmp_path.glob("llama-swap-*.key.*")
        assert key_file.read_text(encoding="utf-8") == key
        (model,) = _config(tmp_path)["models"].values()
        assert "--api-key-file" in model["cmd"]
        assert key_file.name in model["cmd"]

    def test_the_key_is_on_no_command_line_and_in_no_log(
        self, tmp_path: Path, spawned: list[list[str]], caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            keys = [_started(tmp_path / name, engine).api_key for name, engine in _ENGINES]
        assert len(spawned) == len(keys) == len(set(keys))
        for (name, _engine), key in zip(_ENGINES, keys, strict=True):
            assert key is not None
            assert key not in caplog.text
            assert not any(key in word for argv in spawned for word in argv)
            (model,) = _config(tmp_path / name)["models"].values()
            assert key not in model["cmd"]

    def test_an_engine_that_reads_a_variable_gets_no_key_file(
        self, tmp_path: Path, spawned: list[list[str]]
    ) -> None:
        swap = _started(tmp_path, TEI)
        assert list(tmp_path.glob("llama-swap-*.key.*")) == []
        (model,) = _config(tmp_path)["models"].values()
        assert f"API_KEY={swap.api_key}" in model["env"]

    def test_a_restart_makes_a_new_key_for_the_client_that_binds_again(
        self, tmp_path: Path, spawned: list[list[str]], probe: _Probe
    ) -> None:
        swap = _started(tmp_path)
        first = swap.api_key
        peer = SwapManager(tmp_path, SwapGroup.CHAT)
        (record,) = sm.recorded_states(tmp_path, SwapGroup.CHAT)
        assert peer.bind(record)
        assert peer.api_key == first
        swap.start([_launch()], engines=engines_for_all_roles(LLAMA))
        assert swap.api_key != first
        (record,) = sm.recorded_states(tmp_path, SwapGroup.CHAT)
        assert peer.bind(record)
        assert peer.api_key == swap.api_key

    def test_a_start_that_can_make_no_key_starts_no_process(
        self, tmp_path: Path, spawned: list[list[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_key() -> str:
            raise OSError("no random source")

        monkeypatch.setattr(sm, "new_key", no_key)
        with pytest.raises(OSError, match="no random source"):
            _started(tmp_path)
        assert spawned == []
        assert sm.recorded_states(tmp_path, SwapGroup.CHAT) == []

    def test_a_stop_forgets_the_key_and_removes_its_file(
        self, tmp_path: Path, spawned: list[list[str]]
    ) -> None:
        swap = _started(tmp_path)
        swap.shutdown()
        assert swap.api_key is None
        assert list(tmp_path.glob("llama-swap-*.key.*")) == []

    def test_a_bound_process_forgets_the_key_and_leaves_the_files(
        self, tmp_path: Path, spawned: list[list[str]]
    ) -> None:
        _started(tmp_path)
        peer = SwapManager(tmp_path, SwapGroup.CHAT)
        (record,) = sm.recorded_states(tmp_path, SwapGroup.CHAT)
        assert peer.bind(record)
        peer.shutdown()
        assert peer.api_key is None
        assert len(list(tmp_path.glob("llama-swap-*.key.*"))) == 1

    def test_a_bind_that_no_router_answers_keeps_no_key(
        self, tmp_path: Path, spawned: list[list[str]], probe: _Probe
    ) -> None:
        _started(tmp_path)
        (record,) = sm.recorded_states(tmp_path, SwapGroup.CHAT)
        probe.status = 401
        peer = SwapManager(tmp_path, SwapGroup.CHAT)
        assert not peer.bind(record)
        assert peer.api_key is None


_ENGINES = sorted((str(name), engine) for name, engine in ADAPTERS.items())


class TestFileModes:
    @_owner_only
    def test_each_file_with_the_key_is_owner_only_from_its_creation(
        self, tmp_path: Path, spawned: list[list[str]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: dict[str, int] = {}
        real = sm.private_opener

        def opener(path: str, flags: int) -> int:
            fd = real(path, flags)
            # The mode before any byte is written.
            created[Path(path).name] = stat.S_IMODE(os.fstat(fd).st_mode)
            return fd

        monkeypatch.setattr(sm, "private_opener", opener)
        old = os.umask(0)
        try:
            swap = _started(tmp_path)
        finally:
            os.umask(old)
        holders = [
            path
            for path in tmp_path.rglob("*")
            if path.is_file() and str(swap.api_key) in path.read_text(encoding="utf-8")
        ]
        assert len(holders) == 3
        assert {stat.S_IMODE(path.stat().st_mode) for path in holders} == {0o600}
        assert {f".{path.name}.tmp" for path in holders} <= set(created)
        assert set(created.values()) == {0o600}

    @_owner_only
    def test_a_wider_leftover_of_the_temp_file_is_not_reused(self, tmp_path: Path) -> None:
        target = tmp_path / "state"
        leftover = tmp_path / f"{sm._STATE_TMP_PREFIX}state{sm._STATE_TMP_SUFFIX}"
        leftover.write_text("old", encoding="utf-8")
        leftover.chmod(0o666)
        sm._atomic_write(target, KEY)
        assert target.read_text(encoding="utf-8") == KEY
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


class TestProbes:
    @pytest.mark.parametrize("key", [KEY, None])
    def test_every_probe_of_a_recorded_router_sends_its_key(
        self, probe: _Probe, key: str | None
    ) -> None:
        state = SwapState(pid=os.getpid(), pgid=None, proxy_port=1, api_key=key)
        sm.state_is_healthy(state)
        sm.engine_readiness(state, now=0.0)
        sm.member_models(state)
        sm._unload_models(1, key)
        wanted = None if key is None else _BEARER
        assert [header for _route, header in probe.sent] == [wanted] * 4

    def test_the_reads_of_an_own_router_send_the_key(
        self, tmp_path: Path, spawned: list[list[str]], probe: _Probe
    ) -> None:
        swap = _started(tmp_path)
        probe.sent.clear()
        swap._ready_models()
        swap._memory_payload(_launch().model_id)
        assert swap._proxy_answers()
        assert [route for route, _header in probe.sent] == ["running", "memory", "running"]
        assert {header for _route, header in probe.sent} == {f"Bearer {swap.api_key}"}


class TestProxyOfTheEnvironment:
    @pytest.fixture(autouse=True)
    def _a_proxy_that_answers_nothing(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        for name in ("NO_PROXY", "no_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(name, raising=False)
        for name in ("HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(name, "http://127.0.0.1:1")
        sm._probe_client.cache_clear()
        yield
        sm._probe_client.cache_clear()

    def test_the_log_read_sends_the_key_to_the_router_itself(self, httpserver: HTTPServer) -> None:
        httpserver.expect_request("/logs/m").respond_with_data("the last line")
        url = httpserver.url_for("/logs/m")
        assert client_mod._fetch_log_tail(url, auth_headers(KEY)) == "the last line"
        assert [r.headers.get("Authorization") for r, _answer in httpserver.log] == [_BEARER]

    def test_a_probe_sends_the_key_to_the_router_itself(self, httpserver: HTTPServer) -> None:
        httpserver.expect_request(sm.UNLOAD_PATH, method="POST").respond_with_json({})
        assert sm._unload_models(httpserver.port, KEY)
        assert [r.headers.get("Authorization") for r, _answer in httpserver.log] == [_BEARER]


class TestRecords:
    @pytest.mark.parametrize("text", ["", "{", "[]", "null", '"k"', '{"pid": "x"}', "{}"])
    def test_a_damaged_record_names_no_engine(self, tmp_path: Path, text: str) -> None:
        path = tmp_path / sm._state_filename(1, "chat")
        path.write_text(text, encoding="utf-8")
        assert sm._load_state(path) is None
        assert not sm.keyless_engine_recorded(tmp_path)

    @pytest.mark.parametrize("raw", [None, 5, "", ["k"], "a b"])
    def test_a_record_with_no_usable_key_is_read_as_one_of_an_older_lilbee(
        self, tmp_path: Path, raw: object
    ) -> None:
        path = tmp_path / sm._state_filename(1, "chat")
        path.write_text(json.dumps({"pid": 1, "api_key": raw}), encoding="utf-8")
        state = sm._load_state(path)
        assert state is not None
        assert state.api_key is None
        assert sm.keyless_engine_recorded(tmp_path)

    def test_a_record_from_before_the_field_is_read(self, tmp_path: Path) -> None:
        path = tmp_path / sm._state_filename(1, "chat")
        path.write_text(json.dumps({"pid": 1, "proxy_port": 2}), encoding="utf-8")
        state = sm._load_state(path)
        assert state is not None
        assert (state.api_key, state.proxy_port) == (None, 2)

    def test_a_record_with_a_key_is_not_one_of_an_older_lilbee(self, tmp_path: Path) -> None:
        path = tmp_path / sm._state_filename(1, "chat")
        path.write_text(json.dumps({"pid": 1, "api_key": KEY}), encoding="utf-8")
        assert not sm.keyless_engine_recorded(tmp_path)


class TestStaleKeyFiles:
    def _key_file(self, folder: Path, owner: int) -> Path:
        path = folder / sm._key_filename(owner, "chat")
        path.write_text(KEY, encoding="utf-8")
        return path

    def test_a_key_file_goes_when_its_owner_is_gone_and_nothing_records_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sm.psutil, "pid_exists", lambda pid: pid == 2)
        gone, alive, recorded = (self._key_file(tmp_path, owner) for owner in (1, 2, 3))
        (tmp_path / sm._state_filename(3, "chat")).write_text("{}", encoding="utf-8")
        unowned = tmp_path / "llama-swap-chat.key.x"
        unowned.write_text(KEY, encoding="utf-8")
        sm._clean_stale_keys(tmp_path)
        assert [path.exists() for path in (gone, alive, recorded, unowned)] == [
            False,
            True,
            True,
            True,
        ]

    @pytest.mark.parametrize("clean", [sm.reap_stale, sm.stop_engine])
    def test_a_reap_and_a_stop_remove_a_stale_key_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean: Callable[[Path], object]
    ) -> None:
        monkeypatch.setattr(sm.psutil, "pid_exists", lambda pid: False)
        monkeypatch.setattr(sm, "_reap_unrecorded_swaps", lambda folder: None)
        key_file = self._key_file(tmp_path, 1)
        clean(tmp_path)
        assert not key_file.exists()

    def test_a_dropped_record_takes_its_key_file_along(self, tmp_path: Path) -> None:
        key_file, other = self._key_file(tmp_path, 1), self._key_file(tmp_path, 2)
        record = tmp_path / sm._state_filename(1, "chat")
        record.write_text("{}", encoding="utf-8")
        sm._drop_record(record)
        assert not record.exists()
        assert not key_file.exists()
        assert other.exists()

    def test_a_record_name_with_no_owner_drops_alone(self, tmp_path: Path) -> None:
        record = tmp_path / "odd"
        record.write_text("{}", encoding="utf-8")
        sm._drop_record(record)
        assert not record.exists()


class TestPortList:
    @pytest.fixture(autouse=True)
    def _own_reservations(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        monkeypatch.setattr(sm, "_reserved_ports", set())
        monkeypatch.setattr(sm, "_live_member_ports", set)
        monkeypatch.setattr(sm, "_is_free", lambda port: True)
        yield

    def _pick(self) -> tuple[int, dict[str, int]]:
        with sm._fleet_ports([_launch()], engines_for_all_roles(MISTRAL)) as ports:
            return ports

    def test_the_list_of_mistral_is_fixed(self) -> None:
        listed = "1719 1720 1723 2049 3659 4045 5060 5061 6000 6566 6665 6666 6667 6668 6669"
        assert MISTRAL.port_choices == (*map(int, listed.split()), 6697, 10080)

    def test_the_first_free_port_of_the_list_is_the_port_of_the_server(self) -> None:
        proxy, members = self._pick()
        assert members == {_launch().model_id: 1719}
        assert proxy not in MISTRAL.port_choices

    def test_a_port_in_use_reserved_or_recorded_is_passed_over(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sm, "_is_free", lambda port: port != 1719)
        monkeypatch.setattr(sm, "_live_member_ports", lambda: {1720})
        sm._reserved_ports.add(1723)
        assert self._pick()[1] == {_launch().model_id: 2049}

    def test_no_free_port_fails_the_start_and_names_the_fix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sm, "_is_free", lambda port: False)
        with pytest.raises(ProviderError, match="Stop a program that uses one") as failed:
            self._pick()
        assert failed.value.kind is ProviderErrorKind.SERVER
        assert "10080" in str(failed.value)
        assert client_text(failed.value) == str(failed.value)
        assert sm._reserved_ports == set()

    def test_a_failed_pick_gives_the_ports_it_took_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(count: int) -> list[int]:
            raise OSError("no ports")

        monkeypatch.setattr(sm, "_pick_free_ports", refuse)
        with pytest.raises(OSError, match="no ports"):
            self._pick()
        assert sm._reserved_ports == set()

    @pytest.mark.parametrize("failure", [None, OSError("no router")])
    def test_a_listed_port_is_free_for_the_next_start_and_any_other_stays_reserved(
        self, monkeypatch: pytest.MonkeyPatch, failure: OSError | None
    ) -> None:
        # On a host that names no range, as Windows, the OS picks the other ports unreserved.
        monkeypatch.setattr(sm, "_ephemeral_range", lambda: (32768, 60999))
        engines = {WorkerRole.CHAT: MISTRAL, WorkerRole.EMBED: LLAMA}
        launches = [_launch(WorkerRole.EMBED), _launch(WorkerRole.CHAT)]
        with contextlib.suppress(OSError), sm._fleet_ports(launches, engines) as (proxy, members):
            if failure is not None:
                raise failure
        assert sm._reserved_ports == {proxy, members[launches[0].model_id]}

    def test_launches_with_and_without_a_list_each_get_their_own_port(self) -> None:
        engines = {WorkerRole.CHAT: MISTRAL, WorkerRole.EMBED: LLAMA}
        launches = [_launch(WorkerRole.EMBED), _launch(WorkerRole.CHAT)]
        with sm._fleet_ports(launches, engines) as (proxy, members):
            assert members[launches[1].model_id] in sm._reserved_ports
        assert set(members) == {launch.model_id for launch in launches}
        assert members[launches[1].model_id] == 1719
        assert len({proxy, *members.values()}) == 3


def test_a_port_with_a_listener_is_not_free() -> None:
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        port = held.getsockname()[1]
        assert not sm._is_free(port)
    assert sm._is_free(port)


def test_the_member_ports_of_a_live_router_are_read_from_its_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for pid, ports in ((1, [1719]), (2, [1720])):
        record = {"pid": pid, "member_ports": ports}
        path = tmp_path / sm._state_filename(pid, "chat")
        path.write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / sm._state_filename(3, "chat")).write_text("{", encoding="utf-8")
    config = str(tmp_path / "llama-swap-chat.1.json")
    monkeypatch.setattr(
        sm,
        "_swap_cmdlines",
        lambda: [(None, ["llama-swap", sm._CONFIG_FLAG, config]), (None, ["x"])],
    )
    monkeypatch.setattr(sm, "_is_live_llama_swap", lambda state: state.pid == 1)
    assert sm._live_member_ports() == {1719}


def _client(handler: Any, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> LlamaServerClient:
    """A client whose own connection answers through *handler*."""
    real = httpx.Client

    def make(**given: Any) -> httpx.Client:
        return real(**{**given, "transport": httpx.MockTransport(handler)})

    monkeypatch.setattr(client_mod.httpx, "Client", make)
    return LlamaServerClient("http://127.0.0.1:1", "m", profile=_PROFILE, **kwargs)


class TestClient:
    def test_each_request_carries_the_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            sent.append(request.headers.get("Authorization"))
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": "AACAPw=="}]})

        _client(handler, monkeypatch, api_key=KEY).embed(["a"])
        assert sent
        assert set(sent) == {_BEARER}

    @pytest.mark.parametrize("key", [KEY, None])
    def test_the_abortable_client_carries_the_key_and_uses_no_proxy(self, key: str | None) -> None:
        client = LlamaServerClient("http://127.0.0.1:1", "m", profile=_PROFILE, api_key=key)
        assert client._async_http().headers.get("Authorization") == (key and _BEARER)
        assert client._async_http().trust_env is False
        assert client._http.trust_env is False

    def test_the_log_read_of_a_dead_server_carries_the_key_of_the_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[dict[str, str]] = []

        def tail(url: str, headers: dict[str, str]) -> str:
            seen.append(headers)
            return ""

        monkeypatch.setattr(client_mod, "_fetch_log_tail", tail)
        for headers in (auth_headers(KEY), {}):
            request = httpx.Request(
                "POST", "http://127.0.0.1:1/v1/embeddings", json={"model": "m"}, headers=headers
            )
            client_mod._upstream_failure_tail(httpx.Response(500, request=request))
        assert [{k.lower(): v for k, v in given.items()} for given in seen] == [
            {"authorization": _BEARER},
            {},
        ]

    def test_a_refused_key_reads_as_an_engine_that_must_be_found_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(401, text="unauthorized")

        client = _client(handler, monkeypatch, api_key=KEY)
        with pytest.raises(ProviderError) as refused:
            client.embed(["a"])
        assert refused.value.kind is ProviderErrorKind.CONNECTION
        assert client_mod.is_connection_failure(refused.value)
        assert KEY not in str(refused.value)


class TestOlderEngine:
    @pytest.fixture
    def cleared(self, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        folders: list[Path] = []
        monkeypatch.setattr(prov_mod, "_clear_engine_dir", folders.append)
        return folders

    def _record(self, folder: Path, key: str | None) -> None:
        folder.mkdir(exist_ok=True)
        path = folder / sm._state_filename(1, "chat")
        path.write_text(json.dumps({"pid": 1, "api_key": key}), encoding="utf-8")

    def test_an_unused_engine_without_a_key_is_stopped(
        self, tmp_path: Path, cleared: list[Path]
    ) -> None:
        self._record(tmp_path, None)
        prov_mod._stop_unused_older_engine(tmp_path, None)
        assert cleared == [tmp_path]

    @pytest.mark.parametrize("is_own", [True, False], ids=["own-hold", "another-instance"])
    def test_only_the_hold_of_the_caller_does_not_count_as_a_use(
        self, tmp_path: Path, cleared: list[Path], is_own: bool
    ) -> None:
        self._record(tmp_path, None)
        hold = hold_user_lock(tmp_path)
        try:
            prov_mod._stop_unused_older_engine(tmp_path, hold if is_own else None)
        finally:
            hold.release_and_check_last()
        assert cleared == ([tmp_path] if is_own else [])

    def test_an_engine_that_another_process_uses_is_left(
        self, tmp_path: Path, cleared: list[Path]
    ) -> None:
        self._record(tmp_path, None)
        holder = hold_user_lock(tmp_path, pid=999_888)
        try:
            prov_mod._stop_unused_older_engine(tmp_path, None)
        finally:
            holder.release_and_check_last()
        assert cleared == []

    def test_an_engine_with_a_key_and_an_empty_folder_are_left(
        self, tmp_path: Path, cleared: list[Path]
    ) -> None:
        prov_mod._stop_unused_older_engine(tmp_path / "none", None)
        self._record(tmp_path / "new", KEY)
        prov_mod._stop_unused_older_engine(tmp_path / "new", None)
        assert cleared == []
        assert not (tmp_path / "none").exists()

    def test_a_folder_without_working_locks_is_left(
        self, tmp_path: Path, cleared: list[Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(prov_mod, "kernel_arbitrates_locks", lambda folder: False)
        self._record(tmp_path, None)
        prov_mod._stop_unused_older_engine(tmp_path, None)
        assert cleared == []

    def test_an_engine_that_was_replaced_before_the_lock_is_left(
        self, tmp_path: Path, cleared: list[Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        answers = iter([True, False])
        monkeypatch.setattr(prov_mod, "keyless_engine_recorded", lambda folder: next(answers))
        prov_mod._stop_unused_older_engine(tmp_path, None)
        assert cleared == []
