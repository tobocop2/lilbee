"""A model file's general.sampling.* values reach an engine that does not apply them itself."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from lilbee.core.config import cfg
from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.fleet.engines.mlx import MLX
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
    return _sent_to(MISTRAL, file_sampling, options)


def _sent_to(engine, file_sampling, options) -> dict:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    client = LlamaServerClient(
        "http://gpu0",
        "m",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0"),
        profile=engine.request_profile(WorkerRole.CHAT),
        file_sampling=lambda: file_sampling or {},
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
        monkeypatch.setattr(gguf_meta, "_kv_via_parser", lambda *_: kv)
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

    def test_top_k_is_an_integer_because_the_engine_reads_an_integer(self) -> None:
        options = gguf_meta.file_sampling_options({"sampling_top_k": "5", "sampling_top_p": "0.9"})
        assert type(options["top_k"]) is int
        assert type(options["top_p"]) is float

    @pytest.mark.parametrize("bad", ["inf", "-inf", "nan"])
    @pytest.mark.parametrize("field", list(gguf_meta.SAMPLING_OPTION_TYPES))
    def test_a_value_that_is_not_finite_is_left_out(self, field, bad) -> None:
        companion = "sampling_top_p" if field == "sampling_top_k" else "sampling_top_k"
        kept = {"top_p": 0.9} if companion == "sampling_top_p" else {"top_k": 5}
        value = "0.9" if companion == "sampling_top_p" else "5"
        assert gguf_meta.file_sampling_options({field: bad, companion: value}) == kept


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

    def test_a_user_setting_wins_over_the_file(self, monkeypatch) -> None:
        """The options come from the config path the dispatch layer uses for a request."""
        monkeypatch.setattr(cfg, "top_p", 0.5)
        monkeypatch.setattr(cfg, "repeat_penalty", 1.0)
        body = _sent(gguf_meta.file_sampling_options(_FILE), cfg.generation_options())
        assert body["top_p"] == 0.5
        assert body["repetition_penalty"] == 1.0
        assert body["top_k"] == 5

    def test_the_file_repeat_penalty_goes_out_under_the_name_mistral_reads(self) -> None:
        body = _sent(gguf_meta.file_sampling_options(_FILE), {})
        assert body["repetition_penalty"] == 1.2
        assert "repeat_penalty" not in body

    def test_a_file_with_no_keys_sends_nothing_new(self) -> None:
        body = _sent({}, {})
        assert not {"temperature", "top_k", "top_p", "min_p", "repeat_penalty"} & body.keys()


@pytest.mark.parametrize(
    ("engine", "name"),
    [
        pytest.param(MISTRAL, "repetition_penalty", id="mistral.rs"),
        pytest.param(MLX, "repetition_penalty", id="mlx-lm"),
        pytest.param(LLAMA, "repeat_penalty", id="llama.cpp"),
        pytest.param(IK_LLAMA, "repeat_penalty", id="ik_llama.cpp"),
    ],
)
def test_a_request_repeat_penalty_goes_out_under_the_name_each_engine_reads(engine, name) -> None:
    other = "repeat_penalty" if name == "repetition_penalty" else "repetition_penalty"
    body = _sent_to(engine, {}, {"repeat_penalty": 1.3})
    assert body[name] == 1.3
    assert other not in body


def _launch(model: str = "m") -> InstanceLaunch:
    return InstanceLaunch(role=WorkerRole.CHAT, argv=[], env_overrides={}, model=model)


def _sampling(profile, role: WorkerRole) -> dict[str, float | int]:
    """The file sampling a client of *role* sends for the model of its launch."""
    header = prov_mod._ModelFileHeader(prov_mod._chat_model_file(role, _launch()))
    return prov_mod._file_sampling_of(profile, header)


class TestWhichEnginesAreRead:
    @pytest.fixture
    def file(self, monkeypatch, tmp_path):
        reads: list[str] = []

        def read(path, *, install):
            reads.append(str(path))
            return dict(_FILE)

        model_file = tmp_path / "m"
        model_file.write_bytes(b"GGUF")
        monkeypatch.setattr(
            "lilbee.providers.engine_params.resolve_model_path", lambda _m: model_file
        )
        monkeypatch.setattr("lilbee.providers.gguf_meta.read_gguf_metadata", read)
        return reads

    def test_mistral_chat_reads_the_file(self, file) -> None:
        profile = MISTRAL.request_profile(WorkerRole.CHAT)
        got = _sampling(profile, WorkerRole.CHAT)
        assert got["temperature"] == 0.05
        assert [Path(p).name for p in file] == ["m"]

    def test_llama_cpp_is_left_to_apply_the_file_itself(self, file) -> None:
        profile = LLAMA.request_profile(WorkerRole.CHAT)
        assert _sampling(profile, WorkerRole.CHAT) == {}
        assert len(file) == 1  # the read of the client build, none for the sampling

    def test_a_role_that_is_not_chat_reads_nothing(self, file) -> None:
        profile = MISTRAL.request_profile(WorkerRole.EMBED)
        assert _sampling(profile, WorkerRole.EMBED) == {}
        assert file == []

    def test_a_model_that_does_not_resolve_sends_nothing(self, monkeypatch) -> None:
        def missing(_model):
            raise ProviderError("gone")

        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", missing)
        profile = MISTRAL.request_profile(WorkerRole.CHAT)
        assert _sampling(profile, WorkerRole.CHAT) == {}
