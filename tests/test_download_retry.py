"""A transfer retries the faults another attempt can clear, and nothing else.

A dropped connection and a transient I/O error are worth another attempt; a
gated repo, a missing file and a cancellation are not. A transfer that goes
quiet raises nothing at all, so the parent process ends it instead. These
tests pin which faults retry, which are reported at once, and that every
download entry point runs under the retry loop.
"""

from __future__ import annotations

import http.server
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import constants as hub_constants

from lilbee.catalog import download as dl
from lilbee.catalog.models import CatalogModel
from lilbee.core.client_text import client_words, full_text
from lilbee.core.remedy import Remedy, Step
from lilbee.providers.fleet.engines import LLAMA
from lilbee.runtime.cancellation import TaskCancelledError


def _entry() -> CatalogModel:
    return CatalogModel(
        hf_repo="user/repo",
        gguf_filename="f.gguf",
        size_gb=1.0,
        min_ram_gb=2,
        description="d",
        featured=False,
        downloads=0,
        task="chat",
    )


def _config() -> dl.DownloadConfig:
    return dl.DownloadConfig(repo_id="user/repo", filename="f.gguf", token=None)


class TestTransientRetries:
    def _run(
        self,
        monkeypatch: pytest.MonkeyPatch,
        outcomes: list[Exception | Path],
    ) -> tuple[Path | None, int]:
        calls = {"n": 0}

        def _fake_transfer(entry: CatalogModel, config: dl.DownloadConfig) -> Path:
            outcome = outcomes[calls["n"]]
            calls["n"] += 1
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(dl, "_hf_download_or_translate", _fake_transfer)
        monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)
        return dl._download_with_retry(_entry(), _config()), calls["n"]

    def test_a_network_fault_retries_and_finishes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        path = Path("/models/f.gguf")
        result, attempts = self._run(
            monkeypatch,
            [
                dl._TransientDownloadError("Network error downloading user/repo: reset"),
                dl._TransientDownloadError("I/O error downloading user/repo: closed"),
                path,
            ],
        )
        assert result == path
        assert attempts == 3

    def test_a_persistent_network_fault_fails_with_the_last_fault(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        faults = [
            dl._TransientDownloadError(f"Network error downloading user/repo: {reason}")
            for reason in "abc"
        ]
        with pytest.raises(RuntimeError, match=r"Network error downloading.*failed 3 times"):
            self._run(monkeypatch, faults)

    def test_the_backoff_grows_between_attempts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Retrying a dropped connection at once repeats the drop."""
        slept: list[float] = []
        monkeypatch.setattr(dl.time, "sleep", lambda seconds: slept.append(seconds))
        monkeypatch.setattr(
            dl,
            "_hf_download_or_translate",
            lambda entry, config: (_ for _ in ()).throw(dl._TransientDownloadError("reset")),
        )

        with pytest.raises(RuntimeError, match="failed 3 times"):
            dl._download_with_retry(_entry(), _config())

        assert slept == [dl._RETRY_BACKOFF_SECONDS, 2 * dl._RETRY_BACKOFF_SECONDS]

    def test_a_real_error_propagates_without_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(RuntimeError, match="repo gone"):
            self._run(monkeypatch, [RuntimeError("repo gone")])

    def test_cancellation_is_never_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(TaskCancelledError):
            self._run(monkeypatch, [TaskCancelledError()])

    def test_an_assertion_failure_is_never_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A defect in the transfer is reported on the first attempt, never rerun."""
        with pytest.raises(AssertionError, match="checksum"):
            self._run(monkeypatch, [AssertionError("checksum mismatch")])

    def test_a_gated_repo_is_never_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A configuration error is not transient, so it is reported at once."""
        with pytest.raises(PermissionError, match="authentication"):
            self._run(monkeypatch, [PermissionError("needs authentication")])


class TestCancelDuringBackoff:
    @staticmethod
    def _fail(monkeypatch: pytest.MonkeyPatch, attempts: list[int]) -> None:
        def work() -> Path:
            attempts.append(1)
            raise dl._TransientDownloadError("reset")

        monkeypatch.setattr(dl, "_RETRY_BACKOFF_SECONDS", 30)
        monkeypatch.setattr(dl, "_CANCEL_POLL_SECONDS", 0.01)
        monkeypatch.setattr(dl, "_hf_download_or_translate", lambda entry, config: work())

    def test_a_cancel_ends_the_wait_between_attempts_at_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        attempts: list[int] = []
        self._fail(monkeypatch, attempts)
        cancel = threading.Event()
        threading.Timer(0.1, cancel.set).start()
        started = time.monotonic()

        with pytest.raises(TaskCancelledError):
            dl._retry_transient(
                lambda: dl._hf_download_or_translate(_entry(), _config()), None, cancel
            )

        assert time.monotonic() - started < 5
        assert attempts == [1]

    def test_an_unset_signal_leaves_the_wait_and_the_retries_whole(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        attempts: list[int] = []
        self._fail(monkeypatch, attempts)
        monkeypatch.setattr(dl, "_RETRY_BACKOFF_SECONDS", 0.02)

        with pytest.raises(RuntimeError, match="failed 3 times"):
            dl._retry_transient(
                lambda: dl._hf_download_or_translate(_entry(), _config()), None, threading.Event()
            )

        assert attempts == [1, 1, 1]


class TestRetryIsOnEveryTransfer:
    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda entry: dl.download_model(entry, engine=LLAMA), id="model"),
            pytest.param(lambda entry: dl.download_mmproj(entry), id="mmproj"),
        ],
    )
    def test_the_transfer_runs_under_the_retry_loop(
        self, call, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Both download entry points must go through the retry loop."""
        retried: list[str] = []
        gguf = tmp_path / "f.gguf"

        def _fake_retried(
            entry: CatalogModel,
            config: dl.DownloadConfig,
            cancel: object = None,
            *,
            on_retry: object = None,
        ) -> Path:
            retried.append(config.filename)
            gguf.write_bytes(b"g")  # lands only when the transfer ran
            return gguf

        monkeypatch.setattr(dl, "_download_with_retry", _fake_retried)
        monkeypatch.setattr(dl, "_models_dir", lambda: tmp_path)
        monkeypatch.setattr(dl, "resolve_filename", lambda entry, engine, **_kw: "f.gguf")
        monkeypatch.setattr(dl, "fetch_remote_file", lambda *a: dl.RemoteFile(size=1, blob="abc"))
        monkeypatch.setattr(dl, "_resolve_mmproj_filename", lambda *a: "mmproj.gguf")

        call(_entry())

        assert retried, "the transfer bypassed the retry loop"

    def test_a_model_download_hands_on_retry_to_every_transfer(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """The model and its projector both report a failed attempt to the caller."""
        heard: list[tuple[int, int, str]] = []
        gguf = tmp_path / "f.gguf"

        def on_retry(attempt: int, attempts: int, cause: str) -> None:
            heard.append((attempt, attempts, full_text(cause)))

        def _fake_transfer(entry: CatalogModel, config: dl.DownloadConfig) -> Path:
            if config.filename not in {name for _a, _n, name in heard}:
                raise dl._TransientDownloadError(config.filename)
            gguf.write_bytes(b"g")
            return gguf

        monkeypatch.setattr(dl, "_hf_download_or_translate", _fake_transfer)
        monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(dl, "_models_dir", lambda: tmp_path)
        monkeypatch.setattr(dl, "resolve_filename", lambda entry, engine, **_kw: "f.gguf")
        monkeypatch.setattr(dl, "fetch_remote_file", lambda *a: dl.RemoteFile(size=1, blob="abc"))
        monkeypatch.setattr(dl, "_resolve_mmproj_filename", lambda *a: "mmproj.gguf")

        dl.download_model(_entry(), engine=LLAMA, on_retry=on_retry)

        assert heard == [(1, 3, "f.gguf"), (1, 3, "mmproj.gguf")]


class TestTransientErrorTranslation:
    """The hub's transient faults must reach the retry loop as transient."""

    def _download(self, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
        def _raise(**_kwargs: object) -> str:
            raise error

        monkeypatch.setattr("huggingface_hub.hf_hub_download", _raise)
        dl._hf_download_or_translate(_entry(), _config())

    @pytest.mark.parametrize(
        "name", ["ConnectError", "TimeoutException", "ReadError", "RemoteProtocolError"]
    )
    def test_a_network_error_from_hub_is_transient(
        self, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        """Hub raises httpx2 errors, which are not httpx errors."""
        import httpx2

        with pytest.raises(dl._TransientDownloadError, match="Network error"):
            self._download(monkeypatch, getattr(httpx2, name)("refused"))

    def test_an_io_error_is_transient(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(dl._TransientDownloadError, match="I/O error"):
            self._download(monkeypatch, OSError("disk hiccup"))


class _MadeUpHub:
    """A loopback server that answers each request of the hub library with one fixed reply."""

    def __init__(self) -> None:
        self.status = 200
        self.headers: dict[str, str] = {}
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self) -> None:
                self.send_response(owner.status)
                for name, value in owner.headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[_MadeUpHub]:
    """The real hub library, pointed at a made-up server, with no waits between attempts."""
    made_up = _MadeUpHub()
    thread = threading.Thread(target=made_up.server.serve_forever, daemon=True)
    thread.start()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", False)
    _point_at(monkeypatch, made_up.url)
    monkeypatch.setattr(dl.time, "sleep", lambda seconds: None)
    yield made_up
    made_up.server.shutdown()
    made_up.server.server_close()
    thread.join()


def _point_at(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setattr(hub_constants, "ENDPOINT", url)
    monkeypatch.setattr(
        hub_constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        url + "/{repo_id}/resolve/{revision}/{filename}",
    )


def _refusal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, token: str | None = None
) -> tuple[Exception, int]:
    """The error of a real transfer of user/repo, and how often the transfer was tried."""
    attempts = []
    real = huggingface_hub.hf_hub_download

    def counted(**kwargs: object) -> str:
        attempts.append(1)
        return real(**kwargs)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", counted)
    config = dl.DownloadConfig(
        repo_id="user/repo", filename="f.gguf", token=token, cache_dir=str(tmp_path)
    )
    with pytest.raises(Exception) as raised:
        dl._download_with_retry(_entry(), config)
    return raised.value, len(attempts)


class TestAFileTheHubCannotLookUp:
    def test_no_connection_is_a_network_error(
        self, hub: _MadeUpHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with socket.socket() as closed:
            closed.bind(("127.0.0.1", 0))
            port = closed.getsockname()[1]
        _point_at(monkeypatch, f"http://127.0.0.1:{port}")

        error, attempts = _refusal(monkeypatch, tmp_path)

        assert type(error) is RuntimeError
        assert str(error).startswith("Network error downloading user/repo: ")
        assert str(error).lower().count("check your connection") == 1
        assert client_words(error) == (
            "lilbee could not connect to HuggingFace for user/repo. "
            "Check your connection and try again."
        )
        assert attempts == 1

    def test_offline_mode_says_that_downloads_are_off(
        self, hub: _MadeUpHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(hub_constants, "HF_HUB_OFFLINE", True)

        error, attempts = _refusal(monkeypatch, tmp_path)

        assert type(error) is dl.OfflineDownloadError
        assert str(error) == "Downloads are switched off, so user/repo was not fetched."
        assert client_words(error) == (
            "Downloads are switched off, so lilbee did not fetch the file."
        )
        assert attempts == 1

    @pytest.mark.parametrize(
        ("status", "advice"),
        [
            pytest.param(403, "", id="forbidden"),
            pytest.param(404, "", id="not-found-without-a-hub-code"),
            pytest.param(451, "", id="unavailable-for-legal-reasons"),
            pytest.param(407, " The proxy asks for a sign-in.", id="proxy"),
            pytest.param(429, " Try again later.", id="busy"),
            pytest.param(500, " Try again later.", id="server-error"),
            pytest.param(503, " Try again later.", id="unavailable"),
        ],
    )
    def test_a_status_is_named(
        self,
        hub: _MadeUpHub,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        status: int,
        advice: str,
    ) -> None:
        hub.status = status

        error, attempts = _refusal(monkeypatch, tmp_path)

        expected = f"HuggingFace did not give 'f.gguf' of user/repo (HTTP {status}).{advice}"
        assert type(error) is RuntimeError
        assert str(error) == expected
        assert client_words(error) == expected
        assert attempts == 1

    def test_a_missing_sign_in_asks_for_the_login_step(
        self, hub: _MadeUpHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        hub.status = 401

        error, _ = _refusal(monkeypatch, tmp_path)

        message = error.args[0]
        assert [part.step for part in message.parts if isinstance(part, Remedy)] == [Step.LOGIN]

    @pytest.mark.parametrize(
        ("token", "advice"),
        [
            pytest.param(None, "It asks for a sign-in. Run `lilbee login`", id="no-token"),
            pytest.param("hf_made_up", "It did not accept your HuggingFace token.", id="token"),
        ],
    )
    def test_a_refused_sign_in_ends_at_once(
        self,
        hub: _MadeUpHub,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        token: str | None,
        advice: str,
    ) -> None:
        hub.status = 401

        error, attempts = _refusal(monkeypatch, tmp_path, token)

        assert str(error).startswith(
            f"HuggingFace did not give 'f.gguf' of user/repo (HTTP 401). {advice}"
        )
        assert client_words(error) == str(error)
        assert attempts == 1

    @pytest.mark.parametrize(
        "headers",
        [
            pytest.param({"ETag": '"abc"'}, id="no-commit-header"),
            pytest.param({"X-Repo-Commit": "a" * 40}, id="no-etag"),
        ],
    )
    def test_a_changed_answer_names_what_changes_it(
        self,
        hub: _MadeUpHub,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        headers: dict[str, str],
    ) -> None:
        hub.headers = headers
        expected = (
            "The answer for user/repo is not what HuggingFace sends. Something between, "
            "for example a proxy or a sign-in page, changes it."
        )

        error, attempts = _refusal(monkeypatch, tmp_path)

        assert type(error) is RuntimeError
        assert str(error).startswith(expected + " ")
        assert client_words(error) == expected
        assert attempts == 1

    def test_a_missing_file_with_the_hub_code_still_does_not_exist(
        self, hub: _MadeUpHub, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        hub.status = 404
        hub.headers = {"X-Error-Code": "EntryNotFound", "X-Repo-Commit": "a" * 40}

        error, attempts = _refusal(monkeypatch, tmp_path)

        assert str(error).startswith("File 'f.gguf' does not exist in user/repo")
        assert attempts == 1
