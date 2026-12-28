"""The read of a model's description: what each answer of the Hub gives."""

from __future__ import annotations

import gzip
import logging
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import httpx2
import pytest
from huggingface_hub.errors import OfflineModeIsEnabled

from conftest import make_mock_services
from lilbee.app.model_description import (
    PART_CHARS,
    description_part,
    hub_repo,
    read_description,
)
from lilbee.app.services import set_services
from lilbee.catalog import hf_client
from lilbee.catalog.hf_client import CARD_BYTE_LIMIT, CardRead, HfClient, read_model_card
from lilbee.catalog.types import DescriptionState
from lilbee.core.config import cfg

REPO = "acme/model-GGUF"
TOKEN = "hf_secretsecret"
_READ = hf_client.read_model_card


@pytest.fixture(autouse=True)
def real_card_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests read cards for real, from a transport of their own."""
    monkeypatch.setattr(hf_client, "read_model_card", _READ)


def _serve(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx2.Request], httpx2.Response]
) -> list[httpx2.Request]:
    """Answer the Hub's requests with *handler*; return the list the requests land in."""
    seen: list[httpx2.Request] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)

    client = httpx2.Client(transport=httpx2.MockTransport(answer))
    monkeypatch.setattr(hf_client, "get_session", lambda: client)
    return seen


def _card(body: bytes, status: int = 200, **headers: str) -> Callable[..., httpx2.Response]:
    return lambda request: httpx2.Response(status, content=body, headers=headers)


def _raising(exc: Exception) -> Callable[..., httpx2.Response]:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise exc

    return handler


def test_the_settings_block_is_cut_and_the_token_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, _card(b"\xef\xbb\xbf---\nlicense: mit\n---\n\n# Model\n"))
    monkeypatch.setattr(hf_client, "hf_token", lambda: TOKEN)
    card = read_model_card(REPO)
    assert (card.state, card.text, card.truncated) == (DescriptionState.AVAILABLE, "# Model", False)
    assert seen[0].url.path == f"/{REPO}/resolve/main/README.md"
    assert seen[0].headers["authorization"] == f"Bearer {TOKEN}"


def test_the_read_writes_no_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _serve(monkeypatch, _card(b"# Model"))
    cache = tmp_path / "hub-cache"
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    before = sorted(cfg.models_dir.rglob("*"))
    assert read_model_card(REPO).state is DescriptionState.AVAILABLE
    assert sorted(cfg.models_dir.rglob("*")) == before
    assert not cache.exists()


def test_a_huge_card_is_cut_at_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _card(b"a" * (CARD_BYTE_LIMIT * 3)))
    card = read_model_card(REPO)
    assert card.truncated
    assert len(card.text) == CARD_BYTE_LIMIT


def test_a_card_that_never_ends_is_read_only_to_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def endless() -> Iterator[bytes]:
        for _ in range(3 * CARD_BYTE_LIMIT // 1000):
            yield b"a" * 1000
        raise AssertionError("read far past the limit")

    _serve(monkeypatch, lambda request: httpx2.Response(200, content=endless()))
    assert read_model_card(REPO).truncated


def test_a_redirect_is_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/moved":
            return httpx2.Response(200, content=b"# Model")
        return httpx2.Response(302, headers={"Location": "/moved"})

    _serve(monkeypatch, answer)
    assert read_model_card(REPO).text == "# Model"


def test_the_card_is_asked_for_uncompressed(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, _card(b"# Model"))
    read_model_card(REPO)
    assert seen[0].headers["Accept-Encoding"] == "identity"


def test_a_compressed_answer_is_not_read(monkeypatch: pytest.MonkeyPatch) -> None:
    body = gzip.compress(b"")
    _serve(
        monkeypatch,
        lambda request: httpx2.Response(
            200, content=iter([body]), headers={"Content-Encoding": "gzip"}
        ),
    )
    assert read_model_card(REPO).state is DescriptionState.OFFLINE


@pytest.mark.parametrize("body", [b"", b"---\nlicense: mit\n---\n"])
def test_a_card_with_no_text_reads_as_none(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    _serve(monkeypatch, _card(body))
    assert read_model_card(REPO).state is DescriptionState.NONE


@pytest.mark.parametrize(
    ("handler", "state"),
    [
        (_card(b"", 404, **{"X-Error-Code": "EntryNotFound"}), DescriptionState.NONE),
        (_card(b"", 404), DescriptionState.NONE),
        (_card(b"", 401, **{"X-Error-Code": "GatedRepo"}), DescriptionState.ACCOUNT_NEEDED),
        (_card(b"", 403), DescriptionState.ACCOUNT_NEEDED),
        (_card(b"", 401), DescriptionState.ACCOUNT_NEEDED),
        (_card(b"", 500), DescriptionState.OFFLINE),
        (_raising(httpx2.ConnectError("no route")), DescriptionState.OFFLINE),
        (_raising(OfflineModeIsEnabled("offline")), DescriptionState.OFFLINE),
        (_raising(httpx2.ReadTimeout("slow")), DescriptionState.TOO_SLOW),
    ],
)
def test_each_failed_read_has_its_state_and_logs_no_address(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    handler: Callable[[httpx2.Request], httpx2.Response],
    state: DescriptionState,
) -> None:
    _serve(monkeypatch, handler)
    monkeypatch.setattr(hf_client, "hf_token", lambda: TOKEN)
    with caplog.at_level(logging.DEBUG, logger="lilbee.catalog.hf_client"):
        card = read_model_card(REPO)
    assert (card.state, card.text) == (state, "")
    logged = "".join(r.getMessage() for r in caplog.records if r.name.startswith("lilbee"))
    assert TOKEN not in logged
    assert "http" not in logged


def test_a_cancelled_read_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _card(b"# Model"))
    assert read_model_card(REPO, cancelled=lambda: True).state is DescriptionState.TOO_SLOW


def test_a_read_past_the_deadline_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, _card(b"# Model"))
    monkeypatch.setattr(hf_client, "_CARD_DEADLINE_S", -1.0)
    assert read_model_card(REPO).state is DescriptionState.TOO_SLOW


def test_only_a_card_is_kept_and_every_other_answer_is_asked_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = HfClient(cfg)
    seen = _serve(monkeypatch, _raising(httpx2.ConnectError("no route")))
    assert client.model_card(REPO).state is DescriptionState.OFFLINE
    assert client.model_card(REPO).state is DescriptionState.OFFLINE
    assert len(seen) == 2

    for status in (401, 404):
        seen = _serve(monkeypatch, _card(b"", status))
        client.model_card(REPO)
        client.model_card(REPO)
        assert len(seen) == 2

    seen = _serve(monkeypatch, _card(b"# Model"))
    assert client.model_card(REPO).text == "# Model"
    assert client.model_card(REPO).text == "# Model"
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("ref", "repo"),
    [
        ("acme/model-GGUF/model-Q4_K_M.gguf", "acme/model-GGUF"),
        ("acme/model-GGUF", "acme/model-GGUF"),
        ("acme/model#mlx", "acme/model"),
        ("openai/gpt-oss-GGUF/gpt.gguf", "openai/gpt-oss-GGUF"),
        ("ollama/llama3:8b", None),
        ("openai/gpt-4", None),
        ("/models/local.gguf", None),
        ("llama3:8b#xdna", None),
        ("acme/model#nonsense", None),
        ("plain-name", None),
    ],
)
def test_only_a_hugging_face_ref_has_a_repo(ref: str, repo: str | None) -> None:
    assert hub_repo(ref) == repo


def _answer(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    _serve(monkeypatch, _card(body))
    set_services(make_mock_services(hf_client=HfClient(cfg)))


def test_the_description_is_cleaned(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, b"<b>Bold</b> ![x](y)\x1b words")
    description = read_description(REPO)
    assert description is not None
    assert description.text == "Bold words"
    assert (description.state, description.parts) == (DescriptionState.AVAILABLE, 1)


def test_a_card_of_images_only_reads_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, b"![x](y)")
    description = read_description(REPO)
    assert description is not None
    assert description.state is DescriptionState.NONE


def test_a_model_from_elsewhere_has_no_description() -> None:
    assert read_description("ollama/llama3:8b") is None


def test_a_long_description_comes_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, b"a" * PART_CHARS + b"b" * PART_CHARS + b"c")
    whole = read_description(REPO)
    assert whole is not None
    parts = [description_part(whole, n) for n in (1, 2, 3, 4)]
    assert [p.text[:1] for p in parts] == ["a", "b", "c", ""]
    assert [p.part for p in parts] == [1, 2, 3, 4]
    assert {p.parts for p in parts} == {3}
    assert {p.total_chars for p in parts} == {2 * PART_CHARS + 1}
    assert "".join(p.text for p in parts) == whole.text
    assert [description_part(whole, n).text for n in (0, -1)] == ["", ""]


def test_the_request_gives_up_on_a_step_after_ten_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _serve(monkeypatch, _card(b"# Model"))
    read_model_card(REPO)
    assert seen[0].extensions["timeout"] == dict.fromkeys(
        ("connect", "read", "write", "pool"), 10.0
    )


def test_the_cancel_check_reaches_the_read(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[Callable[[], bool]] = []

    def read(repo: str, *, cancelled: Callable[[], bool]) -> CardRead:
        got.append(cancelled)
        return CardRead(DescriptionState.NONE)

    monkeypatch.setattr(hf_client, "read_model_card", read)
    set_services(make_mock_services(hf_client=HfClient(cfg)))

    def cancel() -> bool:
        return False

    read_description(REPO, cancelled=cancel)
    assert got == [cancel]


@pytest.mark.parametrize("stop", ["cancel", "deadline"])
def test_a_wait_for_the_headers_ends_at_the_cancel_or_the_deadline(
    monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    release = threading.Event()

    def slow(request: httpx2.Request) -> httpx2.Response:
        release.wait(30)
        return httpx2.Response(200, content=b"# Model")

    _serve(monkeypatch, slow)
    if stop == "deadline":
        monkeypatch.setattr(hf_client, "_CARD_DEADLINE_S", 0.3)
    began = time.monotonic()
    card = read_model_card(REPO, cancelled=lambda: stop == "cancel")
    took = time.monotonic() - began
    release.set()
    assert card.state is DescriptionState.TOO_SLOW
    assert took < 5


def test_the_read_runs_on_a_thread_that_does_not_hold_the_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon: list[bool] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        daemon.append(threading.current_thread().daemon)
        return httpx2.Response(200, content=b"# Model")

    _serve(monkeypatch, answer)
    assert read_model_card(REPO).state is DescriptionState.AVAILABLE
    assert daemon == [True]


def test_the_read_passes_the_repo_and_the_cancel_check_and_keeps_the_cut_flag() -> None:
    services = make_mock_services(hf_client=MagicMock())
    services.hf_client.model_card.return_value = CardRead(DescriptionState.AVAILABLE, "About", True)
    set_services(services)

    def cancelled() -> bool:
        return False

    description = read_description(REPO, cancelled=cancelled)
    services.hf_client.model_card.assert_called_once_with(REPO, cancelled=cancelled)
    assert description is not None and description.truncated


def test_the_client_reads_the_card_of_the_repo_with_the_cancel_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[object] = []

    def read(repo: str, *, cancelled: Callable[[], bool]) -> CardRead:
        seen.extend([repo, cancelled])
        return CardRead(DescriptionState.NONE)

    monkeypatch.setattr(hf_client, "read_model_card", read)

    def cancelled() -> bool:
        return False

    HfClient(cfg).model_card(REPO, cancelled=cancelled)
    assert seen == [REPO, cancelled]


def test_each_step_of_the_read_has_a_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _serve(monkeypatch, _card(b"# Model"))
    read_model_card(REPO)
    limit = hf_client._CARD_STEP_TIMEOUT_S
    assert set(seen[0].extensions["timeout"].values()) == {limit}
