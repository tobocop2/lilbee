"""The Hub file check resolves the token once, however it ends."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from huggingface_hub.errors import GatedRepoError

import lilbee.catalog.download as dl

_REPO = "acme/gated-GGUF"


def _count_token_reads(monkeypatch: pytest.MonkeyPatch, token: object) -> list[object]:
    reads: list[object] = []

    def read() -> object:
        reads.append(token)
        return token

    monkeypatch.setattr(dl, "hf_token", read)
    return reads


def test_a_refused_file_check_reads_the_token_once(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = _count_token_reads(monkeypatch, "hf_secret")

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise GatedRepoError("restricted", response=MagicMock())

    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", refuse)
    with pytest.raises(PermissionError):
        dl.fetch_remote_file(_REPO, "m.gguf")
    assert len(reads) == 1


def test_an_answered_file_check_reads_the_token_once_and_sends_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reads = _count_token_reads(monkeypatch, "hf_secret")
    fake = MagicMock(return_value=SimpleNamespace(size=7, etag="abc"))
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", fake)
    remote = dl.fetch_remote_file(_REPO, "m.gguf")
    assert (remote.size, remote.blob) == (7, "abc")
    assert len(reads) == 1
    assert fake.call_args.kwargs["token"] == "hf_secret"
