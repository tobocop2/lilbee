"""The cross-encoder pair layout: the server's pairs equal Hugging Face ``tokenizer(q, d)``.

The reference ids in fixtures/rerank_pair_hf_reference.json were recorded with
transformers ``AutoTokenizer`` (no remote code) for cross-encoder/ms-marco-MiniLM-L6-v2
and BAAI/bge-reranker-v2-m3. The "server" ids are llama-server b12032 ``/tokenize``
answers (add_special off) for the GGUFs sinjab/ms-marco-MiniLM-L6-v2-F16-GGUF and
gpustack/bge-reranker-v2-m3-GGUF Q4_K_M; their headers are the metadata below.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.rerank_pair import (
    RerankPair,
    cut_longest_first,
    rerank_pair_from_meta,
)
from lilbee.providers.roles import RerankMode, WorkerRole

_REFERENCE = json.loads(
    (Path(__file__).parent / "fixtures" / "rerank_pair_hf_reference.json").read_text(
        encoding="utf-8"
    )
)
_MINILM = "cross-encoder/ms-marco-MiniLM-L6-v2"
_BGE = "BAAI/bge-reranker-v2-m3"

# The texts the reference ids were made from.
_TEXTS = {
    "q": "what is the capital of France",
    "d": "The Eiffel Tower was finished in 1889.",
    "long": " ".join(["Paris is the capital and largest city of France, on the river Seine."] * 40),
    "longq": " ".join(["which city is the capital of the French republic today"] * 12),
}

# The tokenizer fields of each GGUF header, as read_gguf_metadata reports them.
_META = {
    _MINILM: {
        "architecture": "bert",
        "tokenizer_model": "bert",
        "bos_token_id": "101",
        "eos_token_id": "102",
        "sep_token_id": "102",
        "add_bos_token": "True",
        "add_eos_token": "True",
        "add_sep_token": "False",
    },
    # Converted before llama.cpp wrote add_sep_token: the key is absent.
    _BGE: {
        "architecture": "bert",
        "tokenizer_model": "t5",
        "bos_token_id": "0",
        "eos_token_id": "2",
        "sep_token_id": "2",
        "add_bos_token": "True",
        "add_eos_token": "True",
    },
}


def _server_pair(model: str, query: list[int], document: list[int]) -> list[int]:
    """The pair llama.cpp's ``format_prompt_rerank`` builds from the launch flags of *model*."""
    meta = _META[model]
    layout = rerank_pair_from_meta(meta)
    assert layout is not None
    flags = {
        arg.split("=")[0].removeprefix("tokenizer.ggml."): arg.endswith(":true")
        for arg in layout.overrides()[1::2]
    }
    bos, eos = int(meta["bos_token_id"]), int(meta["eos_token_id"])
    sep = int(meta["sep_token_id"])
    ends = [eos] if flags["add_eos_token"] else []
    return [
        *([bos] if flags["add_bos_token"] else []),
        *query,
        *ends,
        *([sep] if flags["add_sep_token"] else []),
        *document,
        *ends,
    ]


@pytest.mark.parametrize("model", [_MINILM, _BGE])
def test_the_pair_the_server_builds_equals_hugging_face_tokenizer_q_d(model: str) -> None:
    server = _REFERENCE[model]["server"]
    assert _server_pair(model, server["q"], server["d"]) == _REFERENCE[model]["hf"]["pair"]


@pytest.mark.parametrize("model", [_MINILM, _BGE])
@pytest.mark.parametrize("cap", [48, 64])
@pytest.mark.parametrize(("query", "document"), [("q", "long"), ("longq", "long"), ("longq", "d")])
def test_a_pair_over_the_cap_is_cut_as_hugging_face_truncation_cuts_it(
    model: str, cap: int, query: str, document: str
) -> None:
    server = _REFERENCE[model]["server"]
    layout = rerank_pair_from_meta(_META[model])
    assert layout is not None
    room = cap - layout.frame_tokens(len)
    kept_query, kept = cut_longest_first(server[query], server[document], room)
    sent = _server_pair(model, list(kept_query), list(kept))
    assert sent == _REFERENCE[model]["hf"][f"trunc{cap} {query},{document}"]
    assert len(sent) == cap


def test_the_query_is_tokenized_once_for_all_candidates() -> None:
    contents: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if request.url.path.endswith("/tokenize"):
            assert body["add_special"] is False
            assert body["parse_special"] is False
            contents.append(body["content"])
            return httpx.Response(200, json={"tokens": [7] * len(body["content"])})
        results = [{"index": i, "relevance_score": 1.0} for i in range(len(body["documents"]))]
        return httpx.Response(200, json={"results": results})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "rerank-0",
        http=http,
        token_cap=64,
        rerank_pair=RerankPair(head=(1,), middle=(2,), tail=(2,)),
        profile=LLAMA.request_profile(WorkerRole.RERANK),
    )
    assert client.rerank("qq", ["a", "bb", "ccc"]) == [1.0, 1.0, 1.0]
    assert contents == ["qq", "a", "bb", "ccc"]


def test_a_cross_encoder_with_no_pair_layout_refuses_before_any_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"no request expected, got {request.url.path}")

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0", "rerank-0", http=http, profile=LLAMA.request_profile(WorkerRole.RERANK)
    )
    with pytest.raises(ProviderError, match="names no start or end token"):
        client.rerank("q", ["a"])


def test_an_llm_reranker_builds_no_pair_and_asks_no_tokenizer() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        logprobs = {"content": [{"top_logprobs": [{"token": "yes", "logprob": 0.0}]}]}
        return httpx.Response(200, json={"choices": [{"logprobs": logprobs}]})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "rerank-0",
        http=http,
        rerank_mode=RerankMode.LLM,
        profile=LLAMA.request_profile(WorkerRole.CHAT),
    )
    assert len(client.rerank("q", ["a", "b"])) == 2
    assert paths == ["/v1/chat/completions", "/v1/chat/completions"]


def test_an_engine_rerank_route_wins_over_llm_mode_and_the_pair() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json=[{"index": 0, "score": 0.25}])

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://gpu0")
    client = LlamaServerClient(
        "http://gpu0",
        "rerank-0",
        http=http,
        rerank_mode=RerankMode.LLM,
        rerank_pair=RerankPair(head=(1,), middle=(2,), tail=(2,)),
        profile=TEI.request_profile(WorkerRole.RERANK),
    )
    assert client.rerank("q", ["a"]) == [0.25]
    assert paths == ["/upstream/rerank-0/rerank"]


# The rule over the tokenizer facts.


def test_a_recorded_add_sep_flag_wins_over_the_vocabulary_default() -> None:
    meta = {**_META[_BGE], "add_sep_token": "False"}
    assert rerank_pair_from_meta(meta) == RerankPair(head=(0,), middle=(2,), tail=(2,))
    meta = {**_META[_MINILM], "add_sep_token": "True"}
    assert rerank_pair_from_meta(meta) == RerankPair(head=(101,), middle=(102, 102), tail=(102,))


def test_absent_flags_take_the_hugging_face_pair_processor_of_the_vocabulary() -> None:
    bert = {"tokenizer_model": "bert", "bos_token_id": "101", "sep_token_id": "102"}
    assert rerank_pair_from_meta(bert) == RerankPair(head=(101,), middle=(102,), tail=(102,))
    roberta = {"tokenizer_model": "gpt2", "bos_token_id": "0", "eos_token_id": "2"}
    assert rerank_pair_from_meta(roberta) == RerankPair(head=(0,), middle=(2, 2), tail=(2,))


def test_flags_that_are_off_drop_their_tokens() -> None:
    meta = {**_META[_BGE], "add_bos_token": "False", "add_eos_token": "false"}
    assert rerank_pair_from_meta(meta) == RerankPair(head=(), middle=(2,), tail=())


@pytest.mark.parametrize(
    "meta",
    [
        None,
        {},
        {"tokenizer_model": "t5", "eos_token_id": "2"},
        {"tokenizer_model": "t5", "bos_token_id": "0"},
        {"tokenizer_model": "t5", "bos_token_id": "zero", "eos_token_id": "2"},
    ],
)
def test_a_file_without_start_and_end_ids_has_no_pair_layout(meta) -> None:
    assert rerank_pair_from_meta(meta) is None


@pytest.mark.parametrize(
    ("layout", "bos", "eos", "sep"),
    [
        (RerankPair(head=(0,), middle=(2, 2), tail=(2,)), "true", "true", "true"),
        (RerankPair(head=(101,), middle=(102,), tail=(102,)), "true", "true", "false"),
        (RerankPair(head=(), middle=(2,), tail=()), "false", "false", "true"),
        (RerankPair(head=(), middle=(), tail=()), "false", "false", "false"),
    ],
)
def test_the_launch_arguments_state_the_three_flags_of_the_layout(layout, bos, eos, sep) -> None:
    assert layout.overrides() == (
        "--override-kv",
        f"tokenizer.ggml.add_bos_token=bool:{bos}",
        "--override-kv",
        f"tokenizer.ggml.add_eos_token=bool:{eos}",
        "--override-kv",
        f"tokenizer.ggml.add_sep_token=bool:{sep}",
    )


def test_the_pair_layout_survives_the_engine_state_file() -> None:
    pair = rerank_pair_from_meta(_META[_BGE])
    launch = InstanceLaunch(
        role=WorkerRole.RERANK, argv=["llama-server"], env_overrides={}, model="m", rerank_pair=pair
    )
    state = json.loads(json.dumps(launch.to_state()))
    assert InstanceLaunch.from_state(state).rerank_pair == pair
    plain = InstanceLaunch(
        role=WorkerRole.EMBED, argv=["llama-server"], env_overrides={}, model="m"
    )
    assert InstanceLaunch.from_state(plain.to_state()).rerank_pair is None


_TEMPLATE = "Judge: {query}\nAgainst: {document}\nVerdict:"


def test_a_rerank_template_of_the_file_is_part_of_the_layout_and_of_the_state_file() -> None:
    pair = rerank_pair_from_meta({**_META[_BGE], "rerank_template": _TEMPLATE})
    assert pair == RerankPair(head=(0,), middle=(2, 2), tail=(2,), template=_TEMPLATE)
    assert RerankPair.from_state(json.loads(json.dumps(pair.to_state()))) == pair


def test_a_state_file_with_no_template_field_still_reads() -> None:
    state = {"head": [0], "middle": [2, 2], "tail": [2]}
    assert RerankPair.from_state(state) == rerank_pair_from_meta(_META[_BGE])


def test_the_frame_is_the_special_tokens_or_the_text_of_the_template() -> None:
    def refuse(text: str) -> int:
        raise AssertionError(f"no text to count, got {text!r}")

    pair = RerankPair(head=(0,), middle=(2, 2), tail=(2,))
    assert pair.frame_tokens(refuse) == 4
    templated = RerankPair(head=(0,), middle=(2, 2), tail=(2,), template=_TEMPLATE)
    assert templated.frame_tokens(len) == len("Judge: \nAgainst: \nVerdict:")
