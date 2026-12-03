"""A chat model under 3.5B parameters gets a repeat penalty of 1.1 by default."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lilbee.providers import gguf_meta
from lilbee.providers.base import (
    InternalOptions,
    ProviderError,
    aux_options,
    is_internal_call,
)
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.provider import FleetProvider, SwapGroup
from lilbee.providers.roles import WorkerRole

_MESSAGES = [{"role": "user", "content": "hi"}]


def _launch(role: WorkerRole = WorkerRole.CHAT) -> InstanceLaunch:
    return InstanceLaunch(role=role, argv=[], env_overrides={}, model="m", engine="llama.cpp")


def _model_file(tmp_path: Path, monkeypatch, meta: dict[str, str] | None) -> None:
    """Make 'm' resolve to a GGUF-looking file whose header reads as *meta*."""
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + b"\0" * 28)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _model: path)
    monkeypatch.setattr(gguf_meta, "read_gguf_metadata", lambda _path: meta)


@pytest.mark.parametrize("count", [500_000_000, 1_500_000_000, 3_200_000_000, 3_499_999_999])
def test_a_chat_model_under_the_cut_gets_one_point_one(tmp_path, monkeypatch, count) -> None:
    _model_file(tmp_path, monkeypatch, {"parameter_count": str(count)})
    assert prov_mod._default_options_of(WorkerRole.CHAT, _launch()) == {"repeat_penalty": 1.1}


@pytest.mark.parametrize("count", [3_500_000_000, 3_800_000_000, 7_200_000_000])
def test_a_chat_model_at_or_over_the_cut_gets_none(tmp_path, monkeypatch, count) -> None:
    _model_file(tmp_path, monkeypatch, {"parameter_count": str(count)})
    assert prov_mod._default_options_of(WorkerRole.CHAT, _launch()) == {}


@pytest.mark.parametrize(
    "meta", [None, {}, {"architecture": "qwen2"}], ids=["none", "empty", "no-count"]
)
def test_a_model_with_no_readable_count_gets_none(tmp_path, monkeypatch, meta) -> None:
    _model_file(tmp_path, monkeypatch, meta)
    assert prov_mod._default_options_of(WorkerRole.CHAT, _launch()) == {}


def test_a_file_that_sets_its_own_penalty_gets_none(tmp_path, monkeypatch) -> None:
    meta = {"parameter_count": "1500000000", "sampling_repeat_penalty": "1.37"}
    _model_file(tmp_path, monkeypatch, meta)
    assert prov_mod._default_options_of(WorkerRole.CHAT, _launch()) == {}


def test_a_file_that_is_not_a_gguf_is_never_read(tmp_path, monkeypatch) -> None:
    path = tmp_path / "weights"
    path.write_text("not a model file", encoding="utf-8")
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _model: path)
    read = MagicMock(return_value={"parameter_count": "1500000000"})
    monkeypatch.setattr(gguf_meta, "read_gguf_metadata", read)
    assert prov_mod._default_options_of(WorkerRole.CHAT, _launch()) == {}
    read.assert_not_called()


def test_a_model_that_does_not_resolve_gets_none(monkeypatch) -> None:
    def unresolved(_model: str) -> Path:
        raise ProviderError("no such model")

    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", unresolved)
    assert prov_mod._default_options_of(WorkerRole.CHAT, _launch()) == {}


@pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION])
def test_only_the_chat_role_gets_a_default(tmp_path, monkeypatch, role) -> None:
    _model_file(tmp_path, monkeypatch, {"parameter_count": "1500000000"})
    assert prov_mod._default_options_of(role, _launch(role)) == {}


def test_an_internal_call_is_told_apart_by_the_options_lilbee_builds_for_it() -> None:
    assert is_internal_call(aux_options(256))
    assert not is_internal_call(None)
    assert not is_internal_call({})
    assert not is_internal_call({"temperature": 0.2, "repeat_penalty": 1.0})
    assert is_internal_call(InternalOptions({"temperature": 0.2}))


def test_a_user_request_that_sets_think_is_not_an_internal_call() -> None:
    assert not is_internal_call({"think": False, "num_predict": 256})
    assert not is_internal_call(dict(aux_options(256)))


def _frames_of(*frames: str) -> Generator[str]:
    """A closable frame stream, as the real client's chat_stream_items returns."""
    yield from frames


def _provider_with(client: MagicMock) -> FleetProvider:
    p = FleetProvider()
    group = SwapGroup(WorkerRole.CHAT.value)
    p._role_group = {WorkerRole.CHAT: group}
    p._swaps = {group: MagicMock()}
    p._clients = {WorkerRole.CHAT: [client]}
    return p


def _client_double() -> MagicMock:
    client = MagicMock()
    client.in_flight = 0
    client.restart_message = None
    client.needs_device_check = False
    return client


def _asked_for_defaults(client: MagicMock) -> bool:
    method = next(
        m for m in (client.chat_result, client.chat_stream_items, client.chat_tools) if m.called
    )
    return method.call_args.kwargs["with_defaults"]


def _call(p: FleetProvider, route: str, options: dict | None) -> None:
    if route == "chat_result":
        p.chat(_MESSAGES, options=options)
    elif route == "chat_stream_items":
        list(p.chat(_MESSAGES, stream=True, options=options))
    else:
        p.chat_with_tools(_MESSAGES, tools=[{"type": "function"}], options=options)


@pytest.mark.parametrize("route", ["chat_result", "chat_stream_items", "chat_tools"])
class TestWhichCallsAskForTheDefault:
    def _client(self, route: str) -> MagicMock:
        from lilbee.providers.base import ChatResult, ChatToolResult

        client = _client_double()
        client.chat_result.return_value = ChatResult(text="a", tool_calls=(), finish_reason="stop")
        client.chat_stream_items.return_value = _frames_of("a")
        client.chat_tools.return_value = ChatToolResult(content="a", tool_calls=[])
        return client

    def test_a_user_call_asks_for_it(self, route) -> None:
        client = self._client(route)
        _call(_provider_with(client), route, {"temperature": 0.2})
        assert _asked_for_defaults(client) is True

    def test_a_call_with_no_options_asks_for_it(self, route) -> None:
        client = self._client(route)
        _call(_provider_with(client), route, None)
        assert _asked_for_defaults(client) is True

    def test_a_user_call_that_sets_think_asks_for_it(self, route) -> None:
        client = self._client(route)
        _call(_provider_with(client), route, {"think": False, "num_predict": 256})
        assert _asked_for_defaults(client) is True

    def test_an_internal_call_asks_for_none(self, route) -> None:
        client = self._client(route)
        _call(_provider_with(client), route, aux_options(256))
        assert _asked_for_defaults(client) is False


class TestTheClientBuiltForTheChatRole:
    def _adopted(self, role: WorkerRole) -> list:
        p = FleetProvider()
        swap = SimpleNamespace(endpoint=lambda: "http://127.0.0.1:1", log_path=Path("swap.log"))
        with p._lock:
            p._adopt_group(SwapGroup(role.value), swap, [_launch(role)])  # type: ignore[arg-type]
        return p._clients[role]

    def test_a_small_chat_model_gets_a_client_with_the_default(self, tmp_path, monkeypatch) -> None:
        _model_file(tmp_path, monkeypatch, {"parameter_count": "1500000000"})
        (client,) = self._adopted(WorkerRole.CHAT)
        assert client._default_options == {"repeat_penalty": 1.1}

    def test_a_large_chat_model_gets_a_client_without_it(self, tmp_path, monkeypatch) -> None:
        _model_file(tmp_path, monkeypatch, {"parameter_count": "7200000000"})
        (client,) = self._adopted(WorkerRole.CHAT)
        assert client._default_options == {}


def test_wiki_page_generation_is_an_internal_call() -> None:
    from lilbee.core.config import cfg
    from lilbee.wiki.page import BuildStats, request_wiki_text

    provider = MagicMock()
    provider.chat.return_value = SimpleNamespace(text="page")
    provider.get_capabilities.return_value = []
    request_wiki_text("label", "prompt", provider, cfg, BuildStats())
    sent = provider.chat.call_args.kwargs["options"]
    assert is_internal_call(sent)
    assert sent["seed"] is not None
