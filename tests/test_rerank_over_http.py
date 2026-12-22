"""Cross-encoder rerank against a server that refuses what llama-server refuses."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.adapters import ROLE_SPECS
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.rerank_pair import rerank_pair_from_meta
from lilbee.providers.roles import WorkerRole
from tests._stub_server import spawned_stub

_META = {"tokenizer_model": "t5", "bos_token_id": "0", "eos_token_id": "2"}


@pytest.fixture
def rank_client() -> Iterator[LlamaServerClient]:
    """A cross-encoder client on a stub started as the rerank role starts llama-server."""
    with spawned_stub(*ROLE_SPECS[WorkerRole.RERANK].extra_args) as base:
        yield LlamaServerClient(
            base,
            "rerank",
            token_cap=512,
            rerank_pair=rerank_pair_from_meta(_META),
            profile=LLAMA.request_profile(WorkerRole.RERANK),
        )


def test_client_reranks_a_cross_encoder_over_real_http(rank_client: LlamaServerClient) -> None:
    assert rank_client.rerank("q", ["a", "bbb"]) == [1.0, 3.0]


def test_a_rank_pooled_server_refuses_embeddings(rank_client: LlamaServerClient) -> None:
    with pytest.raises(ProviderError, match="does not produce embeddings"):
        rank_client.embed(["a"])
