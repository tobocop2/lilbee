"""The gguf-parser probe that refuses a GGUF the bundled engine cannot decode."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from lilbee.catalog.compat import UnsupportedQuantError
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import loadability
from lilbee.providers.fleet.loadability import _named_quant, assert_engine_can_load

_REPO = "prism-ml/Ternary-Bonsai-27B-gguf"
_FILE = "Ternary-Bonsai-27B-Q2_0.gguf"

# The three shapes gguf-parser's output takes, verbatim from the real binary.
_TENSOR_FAILURE = (
    "failed to parse GGUF file: read tensor info 0: "
    "GGMLType(42): This quantized type is currently unsupported"
)
_MISSING_FILE = (
    "failed to parse GGUF file: open http file: stat: do head request: stat: status code 404"
)
_NO_SUCH_HOST = (
    'failed to parse GGUF file: open http file: stat: do head request: do request: Head "x": '
    "lookup nonexistent.invalid: no such host"
)
_REFUSED_READ = "failed to parse GGUF file: read magic: 404 Not Found"
_RATE_LIMITED_READ = "failed to parse GGUF file: read tensor info 7: 429 Too Many Requests"
_CLOSED_CONNECTION = (
    'failed to parse GGUF file: read magic: Get "http://127.0.0.1:39483/acme/tiny-GGUF/resolve/'
    'main/tiny-Q4_K_M.gguf": EOF'
)
_SILENT_CONNECTION = (
    'failed to parse GGUF file: read magic: Get "http://127.0.0.1:33817/acme/tiny-GGUF/resolve/'
    'main/tiny-Q4_K_M.gguf": net/http: timeout awaiting response headers'
)


@pytest.fixture(autouse=True)
def _stub_parser_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The probe must not need a real engine wheel to build its argv."""
    monkeypatch.setattr(loadability, "resolve_gguf_parser", lambda: tmp_path / "gguf-parser")


def _returns(monkeypatch: pytest.MonkeyPatch, output: str, returncode: int) -> list[list[str]]:
    """Stub run_bounded with a fixed result, capturing the argv it was given."""
    calls: list[list[str]] = []

    def _run(argv: list[str], **_kwargs: object) -> tuple[str, int]:
        calls.append(argv)
        return output, returncode

    monkeypatch.setattr(loadability, "run_bounded", _run)
    return calls


def _returns_env(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[list[str], dict[str, str] | None]]:
    """Stub run_bounded with a clean read, capturing each argv and environment."""
    calls: list[tuple[list[str], dict[str, str] | None]] = []

    def _run(argv: list[str], **kwargs: Any) -> tuple[str, int]:
        calls.append((argv, kwargs["env"]))
        return "{}", 0

    monkeypatch.setattr(loadability, "run_bounded", _run)
    return calls


def _returns_each(monkeypatch: pytest.MonkeyPatch, *results: tuple[str, int]) -> list[list[str]]:
    """Stub run_bounded to answer differently on each successive call."""
    calls: list[list[str]] = []
    answers = list(results)

    def _run(argv: list[str], **_kwargs: object) -> tuple[str, int]:
        calls.append(argv)
        return answers[min(len(calls) - 1, len(answers) - 1)]

    monkeypatch.setattr(loadability, "run_bounded", _run)
    return calls


class TestVerdicts:
    def test_refuses_a_tensor_type_the_engine_cannot_decode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _returns(monkeypatch, _TENSOR_FAILURE, 1)
        with pytest.raises(UnsupportedQuantError) as excinfo:
            assert_engine_can_load(_REPO, _FILE)
        assert excinfo.value.quant == "GGMLType(42)"
        assert excinfo.value.ref == f"{_REPO}/{_FILE}"
        assert "--allow-unsupported" in str(excinfo.value)

    def test_allows_a_file_the_parser_reads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _returns(monkeypatch, "{}", 0)
        assert assert_engine_can_load(_REPO, _FILE) is None

    @pytest.mark.parametrize(
        ("output", "case"),
        [
            (_MISSING_FILE, "404"),
            (_NO_SUCH_HOST, "dns"),
            (_REFUSED_READ, "404 in a read"),
            (_RATE_LIMITED_READ, "429 in a read"),
            (_CLOSED_CONNECTION, "connection closed in a read"),
            (_SILENT_CONNECTION, "server silent in a read"),
        ],
        ids=[
            "missing_file",
            "no_such_host",
            "refused_read",
            "rate_limited_read",
            "closed_connection",
            "silent_connection",
        ],
    )
    def test_an_io_failure_is_not_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch, output: str, case: str
    ) -> None:
        """A repo lilbee cannot reach must not read as an unloadable model."""
        _returns(monkeypatch, output, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None

    def test_a_refusal_that_names_no_type_is_still_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The engine refusing on tensor size says as much as it refusing on type."""
        _returns(
            monkeypatch,
            "failed to parse GGUF file: tensor data needs 484218688 bytes but only "
            "457345184 follow the header: a tensor type's block layout does not match",
            1,
        )
        with pytest.raises(UnsupportedQuantError):
            assert_engine_can_load(_REPO, _FILE)

    def test_a_parser_that_will_not_run_is_not_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _raise(argv: list[str], **_kwargs: object) -> tuple[str, int]:
            raise OSError("no such binary")

        monkeypatch.setattr(loadability, "run_bounded", _raise)
        assert assert_engine_can_load(_REPO, _FILE) is None

    def test_a_timeout_is_not_a_verdict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _raise(argv: list[str], **_kwargs: object) -> tuple[str, int]:
            raise subprocess.TimeoutExpired(cmd="gguf-parser", timeout=1.0)

        monkeypatch.setattr(loadability, "run_bounded", _raise)
        assert assert_engine_can_load(_REPO, _FILE) is None


class TestArgv:
    def test_names_the_repo_and_file_and_skips_the_estimate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The probe reads the header only; an estimate would be wasted work."""
        calls = _returns(monkeypatch, "{}", 0)
        assert_engine_can_load(_REPO, _FILE)
        argv = calls[-1]
        assert argv[argv.index("--hf-repo") + 1] == _REPO
        assert argv[argv.index("--hf-file") + 1] == _FILE
        assert "--skip-estimate" in argv

    def test_a_token_reaches_the_parser_in_its_environment_not_its_argv(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An argument would show the token in the process list."""
        calls = _returns_env(monkeypatch)
        assert_engine_can_load(_REPO, _FILE, "hf_secret")
        argv, env = calls[-1]
        assert "hf_secret" not in argv
        assert env is not None
        assert env["HF_TOKEN"] == "hf_secret"

    @pytest.mark.parametrize("anonymous", ["", False, None])
    def test_no_token_leaves_the_environment_of_the_parser_alone(
        self, monkeypatch: pytest.MonkeyPatch, anonymous: str | bool | None
    ) -> None:
        """A blank token would be sent as an empty bearer and rejected."""
        calls = _returns_env(monkeypatch)
        assert_engine_can_load(_REPO, _FILE, anonymous)
        argv, env = calls[-1]
        assert env is None
        assert all(isinstance(arg, str) for arg in argv)


class TestNamedQuant:
    def test_reads_the_type_out_of_the_message(self) -> None:
        assert _named_quant(_TENSOR_FAILURE) == "GGMLType(42)"

    def test_falls_back_to_the_reason_when_no_type_is_named(self) -> None:
        """The fit failure names no type, so the message carries the reason."""
        assert (
            _named_quant(
                "failed to parse GGUF file: tensor data needs 9 bytes but only 8 follow the header"
            )
            == "tensor data needs 9 bytes but only 8 follow the header"
        )

    def test_keeps_the_whole_message_when_it_has_no_prefix(self) -> None:
        assert _named_quant("something new") == "something new"


class TestTransientFailures:
    """A verdict is a property of the file, so it has to repeat."""

    def test_a_failure_that_does_not_repeat_is_not_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A header read cut short reports as a parse failure and then succeeds."""
        truncated = (
            "failed to parse GGUF file: read metadata kv 27: read tokenizer.ggml.merges "
            "value: seek array[string] 138277: unexpected EOF"
        )
        calls = _returns_each(monkeypatch, (truncated, 1), ("{}", 0))
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert len(calls) == 2

    def test_a_connection_that_fails_in_the_second_read_is_not_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _returns_each(monkeypatch, (_TENSOR_FAILURE, 1), (_CLOSED_CONNECTION, 1))
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert len(calls) == 2

    def test_a_failure_that_repeats_is_a_verdict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = _returns(monkeypatch, _TENSOR_FAILURE, 1)
        with pytest.raises(UnsupportedQuantError):
            assert_engine_can_load(_REPO, _FILE)
        assert len(calls) == 2

    def test_a_parser_that_stops_running_is_not_a_verdict(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The retry itself may fail to spawn; that is still not a refusal."""
        calls: list[list[str]] = []

        def _run(argv: list[str], **_kwargs: object) -> tuple[str, int]:
            calls.append(argv)
            if len(calls) == 1:
                return _TENSOR_FAILURE, 1
            raise OSError("no such binary")

        monkeypatch.setattr(loadability, "run_bounded", _run)
        assert assert_engine_can_load(_REPO, _FILE) is None


class TestNoParserAvailable:
    """An install with no engine yet has no parser to ask."""

    def test_a_missing_parser_is_not_a_verdict(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _unavailable() -> Path:
            raise ProviderError("gguf-parser binary not found.")

        monkeypatch.setattr(loadability, "resolve_gguf_parser", _unavailable)
        monkeypatch.setattr(
            loadability,
            "run_bounded",
            lambda *_a, **_kw: pytest.fail("ran a parser it could not resolve"),
        )
        assert assert_engine_can_load(_REPO, _FILE) is None


_GATED = "failed to parse GGUF file: open http file: stat: do head request: status code 401"

_FAKE_PARSER = """#!{python}
import json
import os
import sys
from pathlib import Path

me = Path(sys.argv[0])
plan = json.loads(me.with_name(me.name + ".json").read_text())
calls = me.with_name(me.name + ".calls")
with calls.open("a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
n = len(calls.read_text().splitlines())
wrong_token = plan["token"] is not None and os.environ.get("HF_TOKEN") != plan["token"]
if wrong_token or any(item not in sys.argv for item in plan["needs"]):
    print(plan["refusal"])
    sys.exit(1)
out, code = plan["results"][min(n, len(plan["results"])) - 1]
print(out)
sys.exit(code)
"""


def _plant_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *results: tuple[str, int],
    needs: tuple[str, ...] = (),
    token: str | None = None,
) -> Path:
    """A stand-in parser run as a real process; a run without *needs* or *token* gets a 401."""
    exe = tmp_path / "fake-gguf-parser"
    exe.write_text(_FAKE_PARSER.format(python=sys.executable), encoding="utf-8")
    exe.chmod(0o755)
    exe.with_name(exe.name + ".json").write_text(
        json.dumps({"results": results, "needs": needs, "token": token, "refusal": _GATED}),
        encoding="utf-8",
    )
    monkeypatch.setattr(loadability, "resolve_gguf_parser", lambda: exe)
    return exe


def _recorded_runs(exe: Path) -> list[list[str]]:
    """The argv, minus the program, of every run the stand-in parser saw."""
    calls = exe.with_name(exe.name + ".calls")
    return [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in parser is a shebang script")
class TestAgainstARealParserProcess:
    """The probe starts a process; these checks see what that process was given and did."""

    def test_a_gated_repo_is_checked_when_the_token_is_given(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The token rides along with the repo and file; it does not replace them."""
        _plant_parser(
            tmp_path,
            monkeypatch,
            (_TENSOR_FAILURE, 1),
            needs=("--hf-repo", _REPO, "--hf-file", _FILE),
            token="hf_secret",
        )
        with pytest.raises(UnsupportedQuantError) as excinfo:
            assert_engine_can_load(_REPO, _FILE, "hf_secret")
        # A second run with no token gets the refusal of the gate, which names no type.
        assert excinfo.value.quant == "GGMLType(42)"

    def test_a_gated_repo_is_not_a_verdict_without_the_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Control: the stand-in does refuse a caller that sends no token."""
        monkeypatch.delenv("HF_TOKEN", raising=False)
        _plant_parser(
            tmp_path,
            monkeypatch,
            (_TENSOR_FAILURE, 1),
            needs=("--hf-repo", _REPO, "--hf-file", _FILE),
            token="hf_secret",
        )
        assert assert_engine_can_load(_REPO, _FILE) is None

    def test_a_refusal_comes_from_running_the_resolved_parser(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The program the probe starts is the one that was resolved."""
        exe = _plant_parser(tmp_path, monkeypatch, (_TENSOR_FAILURE, 1))
        with pytest.raises(UnsupportedQuantError) as excinfo:
            assert_engine_can_load(_REPO, _FILE)
        assert excinfo.value.quant == "GGMLType(42)"
        assert len(_recorded_runs(exe)) == 2

    def test_a_failure_that_clears_on_the_second_run_loads(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The second run is the same call as the first, so a read cut short recovers."""
        truncated = "failed to parse GGUF file: read metadata kv 27: unexpected EOF"
        exe = _plant_parser(tmp_path, monkeypatch, (truncated, 1), ("{}", 0))
        assert assert_engine_can_load(_REPO, _FILE, "hf_secret") is None
        first, second = _recorded_runs(exe)
        assert first == second
        assert first[first.index("--hf-repo") + 1] == _REPO
        assert "hf_secret" not in first


_SECRETS = (
    "open https://user:hunter2pass@models.example/m.gguf\nAuthorization: Bearer abc123tokenvalue\n"
)


def _assert_log_hides_secrets(text: str) -> None:
    assert "hunter2pass" not in text
    assert "abc123tokenvalue" not in text
    assert "[redacted]" in text


def test_the_debug_log_of_an_unreachable_repo_hides_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _returns(monkeypatch, _SECRETS + _MISSING_FILE, 1)
    with caplog.at_level("DEBUG", logger="lilbee.providers.fleet.loadability"):
        assert assert_engine_can_load(_REPO, _FILE) is None
    assert "could not reach" in caplog.text
    _assert_log_hides_secrets(caplog.text)


def test_the_debug_log_of_a_probe_that_failed_once_hides_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _returns_each(monkeypatch, (_SECRETS, 1), ("{}", 0))
    with caplog.at_level("DEBUG", logger="lilbee.providers.fleet.loadability"):
        assert assert_engine_can_load(_REPO, _FILE) is None
    assert "failed once" in caplog.text
    _assert_log_hides_secrets(caplog.text)


@pytest.mark.parametrize(
    "output",
    [
        "password: connection refused",
        "password: hunter2pass connection refused",
    ],
)
def test_a_network_failure_that_prints_a_credential_is_still_not_a_verdict(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, output: str
) -> None:
    calls = _returns(monkeypatch, output, 1)
    with caplog.at_level("DEBUG", logger="lilbee.providers.fleet.loadability"):
        assert assert_engine_can_load(_REPO, _FILE) is None
    assert len(calls) == 1
    assert "could not reach" in caplog.text
    assert "hunter2pass" not in caplog.text


def test_the_reason_in_a_refusal_hides_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    reason = "read tensor info 0: bad type via https://user:hunter2pass@models.example/m"
    _returns(monkeypatch, f"failed to parse GGUF file: {reason} Bearer abc123tokenvalue", 1)
    with pytest.raises(UnsupportedQuantError) as excinfo:
        assert_engine_can_load(_REPO, _FILE)
    assert "hunter2pass" not in str(excinfo.value)
    assert "abc123tokenvalue" not in str(excinfo.value)
    assert "[redacted]" in str(excinfo.value)


# Recorded from gguf-parser v0.32.1 against a local server.
_BROKEN_BY_RESET = (
    "failed to parse GGUF file: read magic: read tcp 127.0.0.1:49432->127.0.0.1:44731: "
    "read: connection reset by peer"
)
_ENDED_EARLY = "failed to parse GGUF file: read magic: unexpected EOF"
_CUT_SHORT_FILE = (
    "failed to parse GGUF file: read tensor info 0: read name: read string length: "
    "read uint64: unexpected EOF"
)


def _whole_gguf() -> bytes:
    """A header with one tensor, followed by its four values."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    head += struct.pack("<Q", 1) + b"t" + struct.pack("<IQIQ", 1, 4, 0, 0)
    return head + b"\0" * (-len(head) % 32) + b"\0" * 16


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """A local server in place of the Hub.

    ``body`` is each file that ``files`` does not name. ``cut`` ends a GET early. With a
    ``token``, a request without it is refused.
    """
    state: dict[str, Any] = {
        "body": _whole_gguf(),
        "files": {},
        "cut": False,
        "status": 200,
        "token": None,
        "asked": [],
        "named": [],
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: object) -> None:
            pass

        def _body(self) -> bytes:
            return state["files"].get(self.path.lstrip("/"), state["body"])

        def _head(self) -> None:
            state["asked"].append(self.command)
            wanted = state["token"] and f"Bearer {state['token']}"
            allowed = wanted is None or self.headers.get("Authorization") == wanted
            self.send_response(state["status"] if allowed else 401)
            self.send_header("Content-Length", str(len(self._body())))
            self.end_headers()

        def do_HEAD(self) -> None:
            self._head()

        def do_GET(self) -> None:
            self._head()
            body = self._body()
            self.wfile.write(body[: len(body) // 4] if state["cut"] else body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = f"http://127.0.0.1:{server.server_address[1]}"

    def _url(repo: str, filename: str, **_kwargs: object) -> str:
        state["named"].append((repo, filename))
        return f"{root}/{filename}"

    # raising=False lets the same tests run on a tree that reads no size from the Hub.
    monkeypatch.setattr(loadability, "hf_hub_url", _url, raising=False)
    # The suite runs the Hub library offline, which would end the size read before it is sent.
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()


class TestBrokenAnswerBody:
    def test_a_reset_is_no_verdict_and_needs_one_run(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = _returns(monkeypatch, _BROKEN_BY_RESET, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert len(calls) == 1

    def test_an_early_end_of_a_whole_file_is_no_verdict(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        _returns(monkeypatch, _ENDED_EARLY, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert hub["asked"] == ["HEAD", "GET"]

    def test_an_early_end_on_a_connection_that_stays_broken_is_no_verdict(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        hub["cut"] = True
        _returns(monkeypatch, _ENDED_EARLY, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert hub["asked"] == ["HEAD", "GET"]

    def test_an_early_end_when_the_hub_gives_no_size_is_no_verdict(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        hub["status"] = 500
        _returns(monkeypatch, _ENDED_EARLY, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert set(hub["asked"]) == {"HEAD"}

    def test_an_early_end_of_a_header_that_lilbee_cannot_size_is_no_verdict(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        hub["body"] = b"GGUF" + struct.pack("<I", 99) + _whole_gguf()[8:]
        _returns(monkeypatch, _ENDED_EARLY, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert hub["asked"] == ["HEAD", "GET"]

    def test_a_file_that_is_really_short_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        hub["body"] = _whole_gguf()[:40]
        _returns(monkeypatch, _CUT_SHORT_FILE, 1)
        with pytest.raises(UnsupportedQuantError, match="unexpected EOF"):
            assert_engine_can_load(_REPO, _FILE)

    def test_the_length_check_reads_the_file_that_was_asked_for(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        _returns(monkeypatch, _ENDED_EARLY, 1)
        assert assert_engine_can_load(_REPO, _FILE) is None
        assert hub["named"] == [(_REPO, _FILE)]

    def test_a_short_file_of_a_gated_repository_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        hub["token"] = "hf_secret"
        hub["body"] = _whole_gguf()[:40]
        _returns(monkeypatch, _CUT_SHORT_FILE, 1)
        with pytest.raises(UnsupportedQuantError, match="unexpected EOF"):
            assert_engine_can_load(_REPO, _FILE, token="hf_secret")
        assert hub["asked"] == ["HEAD", "GET"]


_SHARDS = ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]


class TestSplitModelWithAnEarlyEnd:
    @pytest.mark.parametrize("short", _SHARDS)
    def test_a_really_short_shard_is_refused(
        self, short: str, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        hub["files"] = {short: _whole_gguf()[:40]}
        _returns(monkeypatch, _CUT_SHORT_FILE, 1)
        with pytest.raises(UnsupportedQuantError, match="unexpected EOF"):
            assert_engine_can_load(_REPO, _SHARDS[0])

    def test_whole_shards_are_each_read_and_give_no_verdict(
        self, monkeypatch: pytest.MonkeyPatch, hub: dict[str, Any]
    ) -> None:
        _returns(monkeypatch, _ENDED_EARLY, 1)
        assert assert_engine_can_load(_REPO, _SHARDS[0]) is None
        assert hub["named"] == [(_REPO, shard) for shard in _SHARDS]
