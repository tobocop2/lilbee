"""A gated repo does not ask for a login when a token is already set."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from huggingface_hub.errors import GatedRepoError

import lilbee.catalog.download as dl
from lilbee.catalog.models import CatalogModel
from lilbee.catalog.types import ModelTask

_REPO = "acme/gated-GGUF"
_LOGIN_ADVICE = "lilbee login"


def _entry() -> CatalogModel:
    return CatalogModel(
        hf_repo=_REPO,
        gguf_filename="m.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=0,
        task=ModelTask.CHAT,
    )


def _gated(*_args: Any, **_kwargs: Any) -> Any:
    raise GatedRepoError("restricted", response=MagicMock())


def _assert_asks_for_access(message: str) -> None:
    assert _LOGIN_ADVICE not in message
    assert "HF_TOKEN" not in message
    assert "request access" in message.lower()


def test_the_message_asks_for_a_login_when_no_token_is_set() -> None:
    assert _LOGIN_ADVICE in dl.gated_repo_message(_REPO)


def test_the_message_asks_for_access_when_a_token_is_set() -> None:
    _assert_asks_for_access(dl.gated_repo_message(_REPO, token_set=True))


def test_a_refused_transfer_with_a_token_asks_for_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _gated)
    config = dl.DownloadConfig(repo_id=_REPO, filename="m.gguf", token="hf_secret")
    with pytest.raises(PermissionError) as caught:
        dl._hf_download_or_translate(_entry(), config)
    _assert_asks_for_access(str(caught.value))


def test_a_refused_transfer_with_no_token_asks_for_a_login(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _gated)
    config = dl.DownloadConfig(repo_id=_REPO, filename="m.gguf", token=None)
    with pytest.raises(PermissionError, match=_LOGIN_ADVICE):
        dl._hf_download_or_translate(_entry(), config)


def test_a_refused_file_check_with_a_token_asks_for_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "hf_token", lambda: "hf_secret")
    monkeypatch.setattr(dl, "_hf_file_metadata", _gated)
    with pytest.raises(PermissionError) as caught:
        dl.fetch_remote_file(_REPO, "m.gguf")
    _assert_asks_for_access(str(caught.value))


def test_a_refused_listing_with_a_token_asks_for_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dl, "hf_token", lambda: "hf_secret")
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", _gated)
    with pytest.raises(PermissionError) as caught:
        dl._model_info(_REPO, timeout=1.0)
    _assert_asks_for_access(str(caught.value))


def test_a_token_the_hub_cannot_take_still_asks_for_a_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token that cannot travel resolves to False and counts as no token."""
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _gated)
    config = dl.DownloadConfig(repo_id=_REPO, filename="m.gguf", token=False)
    with pytest.raises(PermissionError, match=_LOGIN_ADVICE):
        dl._hf_download_or_translate(_entry(), config)
