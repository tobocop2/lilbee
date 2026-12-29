"""The file that lilbee runs by path in the interpreter of the mlx pack."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee.providers.fleet.engines import mlx
from lilbee.providers.fleet.guard import mlx_guard
from tests.test_mlx_embed_server import FakeBackend, srv

KEY = "test-engine-key"
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "BREW"]


@contextmanager
def _serving(handler: Any) -> Iterator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(10)


def _status(port: int, method: str, path: str, key: str | None = None, body: bytes = b"") -> int:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {} if key is None else {"Authorization": f"Bearer {key}"}
    try:
        conn.request(method, path, body=body, headers=headers)
        return conn.getresponse().status
    finally:
        conn.close()


def _echo_handler() -> tuple[type[BaseHTTPRequestHandler], list[str]]:
    """A handler that answers 200 to every known method, and the requests that reached it."""
    reached: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self) -> None:
            reached.append(f"{self.command} {self.path}")
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return None

    for verb in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"):
        setattr(Handler, f"do_{verb}", Handler._answer)
    return Handler, reached


def test_the_file_is_the_one_that_the_adapter_runs() -> None:
    assert Path(mlx_guard.__file__) == mlx._GUARD
    assert mlx.MLX.key_option.env == mlx_guard.KEY_ENV


class TestRequireKey:
    @pytest.mark.parametrize("key", [None, "", "wrong", KEY + "x", KEY[:-1]])
    @pytest.mark.parametrize("method", METHODS)
    def test_no_method_reaches_the_server_without_the_key(
        self, method: str, key: str | None
    ) -> None:
        handler, reached = _echo_handler()
        mlx_guard.require_key(handler, KEY)
        with _serving(handler) as port:
            assert _status(port, method, "/v1/models", key) == 401
        assert reached == []

    def test_a_request_with_the_key_reaches_the_server(self) -> None:
        handler, reached = _echo_handler()
        mlx_guard.require_key(handler, KEY)
        with _serving(handler) as port:
            assert _status(port, "POST", "/v1/embeddings", KEY, b"{}") == 200
        assert reached == ["POST /v1/embeddings"]

    @pytest.mark.parametrize(
        ("method", "path", "status"),
        [("GET", "/health", 200), ("POST", "/health", 401), ("GET", "/health/x", 401)],
    )
    def test_only_a_get_of_the_health_path_needs_no_key(
        self, method: str, path: str, status: int
    ) -> None:
        handler, _reached = _echo_handler()
        mlx_guard.require_key(handler, KEY)
        with _serving(handler) as port:
            assert _status(port, method, path) == status

    def test_a_refused_request_closes_the_connection_with_its_body_unread(self) -> None:
        handler, reached = _echo_handler()
        mlx_guard.require_key(handler, KEY)
        body = f"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer {KEY}\r\n\r\n".encode()
        with _serving(handler) as port:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/embeddings", body=body)
            answer = conn.getresponse()
            assert (answer.status, answer.getheader("Connection")) == (401, "close")
            conn.close()
        assert reached == []

    def test_a_header_with_bytes_outside_ascii_is_refused(self) -> None:
        handler, reached = _echo_handler()
        mlx_guard.require_key(handler, KEY)
        with _serving(handler) as port:
            assert _status(port, "GET", "/v1/models", "k\xe9y") == 401
        assert reached == []

    def test_the_compare_is_the_constant_time_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        compared: list[tuple[bytes, bytes]] = []

        def _digest(given: bytes, wanted: bytes) -> bool:
            compared.append((given, wanted))
            return False

        monkeypatch.setattr(mlx_guard.hmac, "compare_digest", _digest)
        handler, _reached = _echo_handler()
        mlx_guard.require_key(handler, KEY)
        with _serving(handler) as port:
            # The answer follows compare_digest alone, so no other compare decides.
            assert _status(port, "GET", "/v1/models", KEY) == 401
        assert compared == [(f"Bearer {KEY}".encode(), f"Bearer {KEY}".encode())]

    def test_a_request_line_that_does_not_parse_stays_refused(self) -> None:
        handler = type("Handler", (), {"parse_request": lambda self: False})
        mlx_guard.require_key(handler, KEY)
        assert handler().parse_request() is False  # type: ignore[attr-defined]

    def test_a_handler_without_the_method_stops_the_start(self) -> None:
        with pytest.raises(mlx_guard.GuardError, match="Bare of the mlx pack has no parse_request"):
            mlx_guard.require_key(type("Bare", (), {}), KEY)


class _ChatHandler:
    """The fields of mlx-lm's handler that name what a request asks for."""

    def __init__(self, **asked: object) -> None:
        self.requested_model = asked.get("model", "default_model")
        self.requested_draft_model = asked.get("draft_model", "default_model")
        self.adapter = asked.get("adapters")
        self.response_generator = SimpleNamespace(
            cli_args=SimpleNamespace(model="/m/chat", draft_model=None, adapter_path=None)
        )
        self.validated = False


def _validate(**asked: object) -> _ChatHandler:
    def validate(self: _ChatHandler) -> None:
        self.validated = True

    handler = type("APIHandler", (_ChatHandler,), {"validate_model_parameters": validate})
    mlx_guard.serve_loaded_model_only(handler)
    request = handler(**asked)
    request.validate_model_parameters()  # type: ignore[attr-defined]
    return request


class TestLoadedModelOnly:
    @pytest.mark.parametrize("asked", [{}, {"model": "default_model"}, {"model": "/m/chat"}])
    def test_the_loaded_model_is_served(self, asked: dict[str, object]) -> None:
        assert _validate(**asked).validated

    @pytest.mark.parametrize(
        ("asked", "message"),
        [
            ({"model": "org/other"}, "model must name the loaded model"),
            ({"draft_model": "org/other"}, "draft_model must name the loaded draft model"),
            ({"adapters": "/tmp/a"}, "adapters must name the loaded adapters"),
        ],
    )
    def test_another_name_is_refused(self, asked: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _validate(**asked)

    def test_a_handler_without_the_method_stops_the_start(self) -> None:
        with pytest.raises(mlx_guard.GuardError, match="has no validate_model_parameters"):
            mlx_guard.serve_loaded_model_only(type("APIHandler", (), {}))


@pytest.fixture
def process(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """The process state that main changes, put back after the test."""
    monkeypatch.setenv(mlx_guard.KEY_ENV, KEY)
    monkeypatch.setattr(sys, "argv", ["mlx_guard.py"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    return monkeypatch


def _chat_module(**names: object) -> SimpleNamespace:
    handler = type(
        "APIHandler", (BaseHTTPRequestHandler,), {"validate_model_parameters": lambda self: None}
    )
    return SimpleNamespace(**{"__name__": "mlx_lm.server", "APIHandler": handler, **names})


class TestMain:
    @pytest.mark.parametrize("argv", [[], ["serve"], ["--model", "m"]])
    def test_an_unknown_server_name_is_a_usage_error(
        self, argv: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert mlx_guard.main(argv) == 2
        assert "chat|embed" in capsys.readouterr().err

    @pytest.mark.parametrize("value", [None, ""])
    def test_no_server_starts_without_a_key(
        self, process: pytest.MonkeyPatch, value: str | None, capsys: pytest.CaptureFixture[str]
    ) -> None:
        process.delenv(mlx_guard.KEY_ENV)
        if value is not None:
            process.setenv(mlx_guard.KEY_ENV, value)
        process.setitem(sys.modules, "mlx_lm.server", _chat_module(main=pytest.fail))
        assert mlx_guard.main(["chat"]) == 1
        assert mlx_guard.KEY_ENV in capsys.readouterr().err

    def test_chat_starts_the_server_with_its_arguments_and_no_key_in_the_environment(
        self, process: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[list[str], bool]] = []
        module = _chat_module(main=lambda: seen.append((sys.argv, mlx_guard.KEY_ENV in os.environ)))
        parse = module.APIHandler.parse_request
        validate = module.APIHandler.validate_model_parameters
        process.setitem(sys.modules, "mlx_lm.server", module)
        assert mlx_guard.main(["chat", "--model", "/m/chat"]) == 0
        assert seen == [(["mlx_guard.py", "--model", "/m/chat"], False)]
        assert module.APIHandler.parse_request is not parse
        assert module.APIHandler.validate_model_parameters is not validate

    def test_the_chat_server_of_the_pack_asks_for_the_key(
        self, process: pytest.MonkeyPatch
    ) -> None:
        answers: list[int] = []
        handler, reached = _echo_handler()
        handler.validate_model_parameters = lambda self: None  # type: ignore[attr-defined]

        def main() -> None:
            with _serving(handler) as port:
                for key in (None, "None", KEY):
                    answers.append(_status(port, "POST", "/v1/chat/completions", key, b"{}"))

        process.setitem(sys.modules, "mlx_lm.server", _chat_module(main=main, APIHandler=handler))
        assert mlx_guard.main(["chat"]) == 0
        assert answers == [401, 401, 200]
        assert reached == ["POST /v1/chat/completions"]

    @pytest.mark.parametrize("missing", ["APIHandler", "main"])
    def test_a_name_that_the_chat_server_lost_serves_nothing(
        self, process: pytest.MonkeyPatch, missing: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        started: list[str] = []
        module = _chat_module(main=lambda: started.append("main"))
        delattr(module, missing)
        process.setitem(sys.modules, "mlx_lm.server", module)
        assert mlx_guard.main(["chat"]) == 1
        assert started == []
        error = capsys.readouterr().err
        assert missing in error
        assert KEY not in error

    @pytest.mark.parametrize("missing", ["parse_request", "validate_model_parameters"])
    def test_a_method_that_the_chat_handler_lost_serves_nothing(
        self, process: pytest.MonkeyPatch, missing: str
    ) -> None:
        started: list[str] = []
        methods = {"parse_request": None, "validate_model_parameters": None}
        del methods[missing]
        module = _chat_module(
            main=lambda: started.append("main"), APIHandler=type("APIHandler", (), methods)
        )
        process.setitem(sys.modules, "mlx_lm.server", module)
        assert mlx_guard.main(["chat"]) == 1
        assert started == []

    def test_a_server_that_does_not_import_serves_nothing(
        self, process: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        process.setitem(sys.modules, "mlx_lm.server", None)
        assert mlx_guard.main(["chat"]) == 1
        assert "mlx_lm.server of the mlx pack does not load" in capsys.readouterr().err

    @pytest.mark.parametrize("missing", ["handler_for", "main"])
    def test_a_name_that_the_embed_server_lost_serves_nothing(
        self, process: pytest.MonkeyPatch, missing: str
    ) -> None:
        started: list[str] = []
        names: dict[str, object] = {
            "handler_for": lambda service: service,
            "main": lambda: started.append("main"),
        }
        del names[missing]
        module = SimpleNamespace(**{"__name__": "mlx_embed_server", **names})
        process.setitem(sys.modules, "mlx_embed_server", module)
        assert mlx_guard.main(["embed"]) == 1
        assert started == []

    def test_the_embed_server_of_the_pack_asks_for_the_key(
        self, process: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        answers: list[int] = []
        body = json.dumps({"input": "a"}).encode()

        def main() -> None:
            handler = srv.handler_for(srv.Service(FakeBackend(), srv.TASK_EMBED, 64))
            with _serving(handler) as port:
                answers.append(_status(port, "POST", "/v1/embeddings", None, body))
                answers.append(_status(port, "POST", "/v1/embeddings", KEY, body))
                answers.append(_status(port, "GET", "/health"))

        process.setattr(srv, "main", main)
        process.setattr(srv, "handler_for", srv.handler_for)
        process.setitem(sys.modules, "mlx_embed_server", srv)
        process.setattr(sys, "executable", str(tmp_path / "python" / "bin" / "python3"))
        assert mlx_guard.main(["embed", "--task", "embed"]) == 0
        assert answers == [401, 200, 200]
        assert sys.path[0] == str(tmp_path.resolve())


def test_the_file_runs_by_path_with_no_import_of_lilbee(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != mlx_guard.KEY_ENV}
    done = subprocess.run(
        [sys.executable, "-I", str(mlx._GUARD), "chat"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
        check=False,
    )
    assert done.returncode == 1
    assert done.stderr.strip() == f"{mlx_guard.KEY_ENV} is not set, so the server does not start."
    imports = [ln for ln in mlx._GUARD.read_text(encoding="utf-8").splitlines() if "import" in ln]
    assert not any("lilbee" in line for line in imports)
