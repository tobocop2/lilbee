"""A model file's general.sampling.* values reach an engine that does not apply them itself."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.roles import WorkerRole

_FILE = {
    "sampling_temperature": "0.05",
    "sampling_top_k": "5",
    "sampling_top_p": "0.9",
    "sampling_min_p": "0.1",
    "sampling_repeat_penalty": "1.2",
}
_MESSAGES = [{"role": "user", "content": "hi"}]


def _sent(file_sampling, options) -> dict:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0"),
        profile=MISTRAL.request_profile(WorkerRole.CHAT),
        file_sampling=file_sampling,
    )
    client._needs_alternation = False
    client.chat(_MESSAGES, options=options)
    return bodies[-1]


class TestReadingTheFile:
    def test_the_sampling_keys_become_chat_options(self, monkeypatch) -> None:
        kv = {
            "general.sampling.temp": gguf_meta._Scalar("0.05", False),
            "general.sampling.top_k": gguf_meta._Scalar("5", False),
            "general.sampling.top_p": gguf_meta._Scalar("0.9", False),
            "general.sampling.min_p": gguf_meta._Scalar("0.1", False),
            "general.sampling.penalty_repeat": gguf_meta._Scalar("1.2", False),
        }
        monkeypatch.setattr(gguf_meta, "_kv_via_parser", lambda _p: kv)
        meta = gguf_meta._read_gguf_metadata_uncached(Path("m.gguf"))
        assert gguf_meta.file_sampling_options(meta) == {
            "temperature": 0.05,
            "top_k": 5,
            "top_p": 0.9,
            "min_p": 0.1,
            "repeat_penalty": 1.2,
        }

    def test_a_file_with_no_sampling_keys_gives_no_options(self) -> None:
        assert gguf_meta.file_sampling_options({"architecture": "qwen3"}) == {}
        assert gguf_meta.file_sampling_options(None) == {}

    def test_an_unreadable_value_is_left_out(self) -> None:
        meta = {"sampling_temperature": "hot", "sampling_top_k": "5"}
        assert gguf_meta.file_sampling_options(meta) == {"top_k": 5}


class TestTheBody:
    def test_the_file_values_fill_a_request_with_no_sampling_field(self) -> None:
        body = _sent(gguf_meta.file_sampling_options(_FILE), {})
        assert body["temperature"] == 0.05
        assert body["top_k"] == 5
        assert body["top_p"] == 0.9
        assert body["min_p"] == 0.1

    def test_a_request_value_wins_over_the_file(self) -> None:
        body = _sent(gguf_meta.file_sampling_options(_FILE), {"temperature": 1.5, "top_k": 40})
        assert body["temperature"] == 1.5
        assert body["top_k"] == 40
        assert body["top_p"] == 0.9

    def test_a_user_setting_wins_over_the_file(self) -> None:
        # The dispatch layer merges the user settings into the options before the client.
        body = _sent(gguf_meta.file_sampling_options(_FILE), {"top_p": 0.5, "repeat_penalty": 1.0})
        assert body["top_p"] == 0.5
        assert body["repeat_penalty"] == 1.0

    def test_a_file_with_no_keys_sends_nothing_new(self) -> None:
        body = _sent({}, {})
        assert not {"temperature", "top_k", "top_p", "min_p", "repeat_penalty"} & body.keys()


def _launch(model: str = "m") -> InstanceLaunch:
    return InstanceLaunch(role=WorkerRole.CHAT, argv=[], env_overrides={}, model=model)


class TestWhichEnginesAreRead:
    @pytest.fixture
    def file(self, monkeypatch):
        reads: list[str] = []

        def read(path):
            reads.append(str(path))
            return dict(_FILE)

        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda m: Path(m))
        monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", read)
        return reads

    def test_mistral_chat_reads_the_file(self, file) -> None:
        profile = MISTRAL.request_profile(WorkerRole.CHAT)
        got = prov_mod._file_sampling_of(profile, WorkerRole.CHAT, _launch())
        assert got["temperature"] == 0.05
        assert file == ["m"]

    def test_llama_cpp_is_left_to_apply_the_file_itself(self, file) -> None:
        profile = LLAMA.request_profile(WorkerRole.CHAT)
        assert prov_mod._file_sampling_of(profile, WorkerRole.CHAT, _launch()) == {}
        assert file == []

    def test_a_role_that_is_not_chat_reads_nothing(self, file) -> None:
        profile = MISTRAL.request_profile(WorkerRole.EMBED)
        assert prov_mod._file_sampling_of(profile, WorkerRole.EMBED, _launch()) == {}
        assert file == []

    def test_a_model_that_does_not_resolve_sends_nothing(self, monkeypatch) -> None:
        def missing(_model):
            raise ProviderError("gone")

        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", missing)
        profile = MISTRAL.request_profile(WorkerRole.CHAT)
        assert prov_mod._file_sampling_of(profile, WorkerRole.CHAT, _launch()) == {}
