import asyncio
import errno
import json
import signal
import subprocess
import sys
import time
from unittest import mock

import pytest
from filelock import FileLock
from typer.testing import CliRunner

from conftest import clean_env
from lilbee.cli import app
from lilbee.cli.launchers.server import _TERMINATE_GRACE_S, OLDER_SERVER
from lilbee.core.config import cfg
from lilbee.server.auth import server_json_path

runner = CliRunner()

_SERVER_START_TIMEOUT_S = 120.0
_SERVER_STOP_TIMEOUT_S = 60.0
_OPEN_WAITING_LINE = "Waiting for another lilbee process to finish with the library"


def _close_coro(coro, *_args, **_kwargs):
    """Consume and close the coroutine so Python doesn't warn about it; return exit status 0."""
    coro.close()
    return 0


def _no_locks_available() -> OSError:
    """The error a file lock raises on a mount without a lock daemon, on any platform."""
    return OSError(errno.ENOLCK, "No locks available")


@pytest.fixture(autouse=True)
def _no_exit_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop an in-process server run from ending this process 60 s later."""
    monkeypatch.setattr("lilbee.cli.commands.servers.arm_exit_deadline", lambda _seconds: None)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    # CI sets LILBEE_DATA at workflow level; clear it so the token command's
    # apply_overrides() does not clobber cfg.data_dir during invocation.
    monkeypatch.delenv("LILBEE_DATA", raising=False)
    snapshot = cfg.model_copy()
    cfg.documents_dir = tmp_path / "documents"
    cfg.documents_dir.mkdir(exist_ok=True)
    cfg.data_dir = tmp_path / "data"
    cfg.data_dir.mkdir(exist_ok=True)
    cfg.data_root = tmp_path
    cfg.lancedb_dir = tmp_path / "data" / "lancedb"
    yield tmp_path
    for name in type(cfg).model_fields:
        setattr(cfg, name, getattr(snapshot, name))


class TestTokenCommand:
    def test_prints_token_when_server_running(self):
        path = server_json_path()
        path.write_text(json.dumps({"token": "test-secret-token"}))

        result = runner.invoke(app, ["token"])
        assert result.exit_code == 0
        assert "test-secret-token" in result.output

    def test_exits_1_when_no_server(self):
        result = runner.invoke(app, ["token"])
        assert result.exit_code == 1
        assert "No running server found" in result.output

    def test_json_mode_prints_token(self):
        path = server_json_path()
        path.write_text(json.dumps({"token": "json-token-val"}))

        result = runner.invoke(app, ["--json", "token"])
        assert result.exit_code == 0
        data = json.loads(result.output)
        assert data["token"] == "json-token-val"

    def test_json_mode_exits_1_when_no_server(self):
        result = runner.invoke(app, ["--json", "token"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert "error" in data

    def test_corrupted_server_json_exits_1(self):
        path = server_json_path()
        path.write_text("not valid json{{{")

        result = runner.invoke(app, ["token"])
        assert result.exit_code == 1
        assert "Could not read server.json" in result.output

    def test_corrupted_server_json_json_mode(self):
        path = server_json_path()
        path.write_text("not valid json{{{")

        result = runner.invoke(app, ["--json", "token"])
        assert result.exit_code == 1
        data = json.loads(result.output)
        assert "error" in data
        assert "Could not read server.json" in data["error"]

    @pytest.mark.parametrize(("flags", "key"), [([], "person-key"), (["--agent"], "agent-key")])
    def test_each_caller_has_its_own_key(self, flags, key):
        keys = {"token": "person-key", "agent_token": "agent-key"}
        server_json_path().write_text(json.dumps(keys), encoding="utf-8")

        plain = runner.invoke(app, ["token", *flags])
        as_json = runner.invoke(app, ["--json", "token", *flags])

        assert (plain.exit_code, plain.output) == (0, f"{key}\n")
        assert json.loads(as_json.output) == {"token": key}

    def test_an_older_server_has_no_key_for_agents(self):
        server_json_path().write_text(json.dumps({"token": "person-key"}), encoding="utf-8")

        plain = runner.invoke(app, ["token", "--agent"])
        as_json = runner.invoke(app, ["--json", "token", "--agent"])

        assert (plain.exit_code, plain.output) == (1, f"{OLDER_SERVER}\n")
        assert as_json.exit_code == 1
        assert json.loads(as_json.output) == {"error": OLDER_SERVER}

    def test_missing_token_key_returns_empty(self):
        path = server_json_path()
        path.write_text(json.dumps({"other": "field"}))

        result = runner.invoke(app, ["token"])
        assert result.exit_code == 0


class TestServeCommand:
    @mock.patch("lilbee.cli.commands.servers.install_health_access_filter")
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_default_host_port(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        mock_install_filter,
    ):
        mock_create_app.return_value = "fake_app"
        result = runner.invoke(app, ["serve"])
        assert result.exit_code == 0
        mock_run_main.assert_called_once()
        mock_setup_logging.assert_called_once()
        mock_install_filter.assert_called_once()

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_the_server_builds_its_app_with_the_models_of_config_toml(
        self, mock_create_app, mock_run_main, mock_setup_logging, tmp_path, monkeypatch
    ):
        root = tmp_path / "served"
        root.mkdir()
        (root / "config.toml").write_text(
            'chat_model = "ollama/phi3:latest"\n'
            'embedding_model = "ollama/nomic-embed-text:latest"\n',
            encoding="utf-8",
        )
        monkeypatch.setenv("LILBEE_DATA", str(root))
        seen: list[tuple[str, str]] = []

        def build_app():
            seen.append((str(cfg.chat_model), str(cfg.embedding_model)))
            return "fake_app"

        mock_create_app.side_effect = build_app
        result = runner.invoke(app, ["serve", "--data-dir", str(root)])
        assert result.exit_code == 0
        assert seen == [("ollama/phi3:latest", "ollama/nomic-embed-text:latest")]

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_custom_host_port(self, mock_create_app, mock_run_main, mock_setup_logging):
        mock_create_app.return_value = "fake_app"
        result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--port", "8080"])
        assert result.exit_code == 0
        mock_run_main.assert_called_once()

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_short_flags(self, mock_create_app, mock_run_main, mock_setup_logging):
        mock_create_app.return_value = "fake_app"
        result = runner.invoke(app, ["serve", "-H", "0.0.0.0", "-p", "9000"])
        assert result.exit_code == 0
        mock_run_main.assert_called_once()


class TestPortFile:
    def test_port_file_path(self):
        from lilbee.cli.commands.servers import port_file

        assert port_file() == cfg.data_dir / "server.port"


class TestLogLoopException:
    def test_logs_exception_from_context(self, caplog):
        import logging

        from lilbee.cli.commands.servers import _log_loop_exception

        err = RuntimeError("task blew up")
        with caplog.at_level(logging.ERROR, logger="lilbee.cli.commands.servers"):
            _log_loop_exception(mock.MagicMock(), {"exception": err})
        assert "asyncio task error" in caplog.text
        assert "task blew up" in caplog.text

    def test_logs_message_when_no_exception(self, caplog):
        import logging

        from lilbee.cli.commands.servers import _log_loop_exception

        with caplog.at_level(logging.ERROR, logger="lilbee.cli.commands.servers"):
            _log_loop_exception(mock.MagicMock(), {"message": "task was destroyed"})
        assert "asyncio task error: task was destroyed" in caplog.text


class TestRunServer:
    def test_writes_and_cleans_port_file(self):
        from lilbee.cli.commands.servers import _run_server

        sock = mock.MagicMock()
        sock.getsockname.return_value = ("127.0.0.1", 54321)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = [mock.MagicMock(sockets=[sock])]
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        port_path = cfg.data_dir / "server.port"
        # Port file should be cleaned up after shutdown
        assert not port_path.exists()
        fake_server_obj.startup.assert_awaited_once()
        fake_server_obj.main_loop.assert_awaited_once()
        fake_server_obj.shutdown.assert_awaited_once()

    def test_writes_correct_port(self):
        from lilbee.cli.commands.servers import _run_server

        sock = mock.MagicMock()
        sock.getsockname.return_value = ("127.0.0.1", 9999)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = [mock.MagicMock(sockets=[sock])]
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        written_port = None

        async def capture_port() -> None:
            nonlocal written_port
            port_path = cfg.data_dir / "server.port"
            if port_path.exists():
                written_port = port_path.read_text()

        fake_server_obj.main_loop = capture_port
        fake_config = mock.MagicMock()

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        assert written_port == "9999"

    def test_cleans_port_file_on_error(self):
        from lilbee.cli.commands.servers import _run_server

        sock = mock.MagicMock()
        sock.getsockname.return_value = ("127.0.0.1", 12345)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = [mock.MagicMock(sockets=[sock])]
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock(side_effect=RuntimeError("boom"))
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()

        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        assert not (cfg.data_dir / "server.port").exists()

    def test_failed_startup_releases_the_hook_and_skips_shutdown(self):
        from lilbee.app.services import request_server_exit
        from lilbee.cli.commands.servers import _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.startup = mock.AsyncMock(side_effect=RuntimeError("bind failed"))
        fake_server_obj.shutdown = mock.AsyncMock()

        with pytest.raises(RuntimeError, match="bind failed"):
            asyncio.run(_run_server(fake_server_obj, mock.MagicMock(), "127.0.0.1"))

        fake_server_obj.shutdown.assert_not_awaited()
        assert request_server_exit(0) is False

    def test_no_servers_skips_port_file(self):
        from lilbee.cli.commands.servers import _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = []
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        assert not (cfg.data_dir / "server.port").exists()

    def test_registers_exit_hook_while_serving(self):
        """The shutdown route stops this loop; the hook clears on the way out."""
        from lilbee.app.services import request_server_exit
        from lilbee.cli.commands.servers import _HARD_EXIT_GRACE_S, _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = []
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        seen: list[bool] = []

        async def capture_hook() -> None:
            seen.append(request_server_exit())

        fake_server_obj.main_loop = capture_hook
        full_grace = _HARD_EXIT_GRACE_S + 1
        fake_server_obj.config.timeout_graceful_shutdown = full_grace
        fake_config = mock.MagicMock()

        status = asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        assert seen == [True]
        assert fake_server_obj.should_exit is True
        assert request_server_exit() is False
        assert status == 0
        assert fake_server_obj.config.timeout_graceful_shutdown == full_grace

    def test_a_hard_exit_cuts_the_wait_for_responses_and_returns_its_status(self):
        """The twin of the test above, where a plain request waits for them and returns 0."""
        from lilbee.app.services import request_server_exit
        from lilbee.cli.commands.servers import _HARD_EXIT_GRACE_S, _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = []
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        async def hard_exit() -> None:
            assert request_server_exit(143) is True
            await asyncio.sleep(0.01)

        fake_server_obj.main_loop = hard_exit

        status = asyncio.run(_run_server(fake_server_obj, mock.MagicMock(), "127.0.0.1"))

        assert status == 143
        assert fake_server_obj.should_exit is True
        assert fake_server_obj.config.timeout_graceful_shutdown == _HARD_EXIT_GRACE_S
        fake_server_obj.shutdown.assert_awaited_once()

    def test_loads_config_when_not_loaded(self):
        from lilbee.cli.commands.servers import _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = []
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()
        fake_config.loaded = False

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        fake_config.load.assert_called_once()

    def test_creates_data_dir_for_port_file(self, tmp_path):
        from lilbee.cli.commands.servers import _run_server

        cfg.data_dir = tmp_path / "nonexistent" / "data"

        sock = mock.MagicMock()
        sock.getsockname.return_value = ("127.0.0.1", 8080)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = [mock.MagicMock(sockets=[sock])]
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        # Dir was created, port file cleaned up after shutdown
        assert cfg.data_dir.exists()
        assert not (cfg.data_dir / "server.port").exists()

    @mock.patch("atexit.register")
    def test_registers_atexit_cleanup(self, mock_atexit):
        """Port file cleanup is registered via atexit for SIGTERM resilience."""
        from lilbee.cli.commands.servers import _run_server

        sock = mock.MagicMock()
        sock.getsockname.return_value = ("127.0.0.1", 11111)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = [mock.MagicMock(sockets=[sock])]
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        mock_atexit.assert_called_once()
        cleanup_fn = mock_atexit.call_args[0][0]
        # Write a port file and verify the cleanup function removes it
        port_path = cfg.data_dir / "server.port"
        port_path.write_text("11111")
        cleanup_fn()
        assert not port_path.exists()

    def test_installs_loop_exception_handler(self):
        from lilbee.cli.commands.servers import _log_loop_exception, _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = []
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        seen_handler = None

        async def capture_handler() -> None:
            nonlocal seen_handler
            seen_handler = asyncio.get_running_loop().get_exception_handler()

        fake_server_obj.main_loop = capture_handler
        fake_config = mock.MagicMock()

        asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        assert seen_handler is _log_loop_exception

    def test_a_failed_services_build_ends_the_server_with_a_startup_failure(self):
        import uvicorn

        from lilbee.cli.commands.servers import (
            _STARTUP_FAILED_EXIT_STATUS,
            LOCK_REFUSAL_EXIT_CODE,
            _run_server,
        )
        from lilbee.server.app import create_app

        config = uvicorn.Config(create_app(), host="127.0.0.1", port=0, log_config=None)
        server = uvicorn.Server(config)
        # A server that does start returns at once instead of serving.
        server.should_exit = True

        with mock.patch(
            "lilbee.server.app.get_services", side_effect=RuntimeError("chat model missing")
        ):
            status = asyncio.run(_run_server(server, config, "127.0.0.1"))

        assert status == _STARTUP_FAILED_EXIT_STATUS
        assert status != LOCK_REFUSAL_EXIT_CODE
        assert not (cfg.data_dir / "server.port").exists()

    def test_a_stop_signal_during_a_failed_start_keeps_its_status(self):
        from lilbee.app.services import request_server_exit
        from lilbee.cli.commands.servers import _run_server

        async def stopped_then_failed():
            request_server_exit(143)
            raise SystemExit(3)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.startup = stopped_then_failed

        status = asyncio.run(_run_server(fake_server_obj, mock.MagicMock(), "127.0.0.1"))

        assert status == 143

    def test_a_port_already_in_use_ends_the_server_with_a_startup_failure(self):
        import socket

        import uvicorn

        from lilbee.cli.commands.servers import _STARTUP_FAILED_EXIT_STATUS, _run_server

        async def no_app(scope, receive, send):
            raise AssertionError("the server served on a port it could not bind")

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
            held.bind(("127.0.0.1", 0))
            held.listen()
            port = held.getsockname()[1]
            config = uvicorn.Config(
                no_app, host="127.0.0.1", port=port, lifespan="off", log_config=None
            )
            status = asyncio.run(_run_server(uvicorn.Server(config), config, "127.0.0.1"))

        assert status == _STARTUP_FAILED_EXIT_STATUS

    def test_does_not_call_shutdown_when_startup_fails(self):
        """If `startup()` raises, `server.servers` was never assigned. Calling
        `shutdown()` then would crash inside uvicorn (`AttributeError: 'Server'
        object has no attribute 'servers'`) and mask the real error. We must
        skip shutdown entirely when startup never completed."""
        from lilbee.cli.commands.servers import _run_server

        fake_server_obj = mock.MagicMock()
        fake_server_obj.startup = mock.AsyncMock(side_effect=RuntimeError("lifespan failed"))
        fake_server_obj.main_loop = mock.AsyncMock()
        fake_server_obj.shutdown = mock.AsyncMock()

        fake_config = mock.MagicMock()

        with pytest.raises(RuntimeError, match="lifespan failed"):
            asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        fake_server_obj.shutdown.assert_not_awaited()
        fake_server_obj.main_loop.assert_not_awaited()

    def test_swallows_attributeerror_from_shutdown(self):
        """When `main_loop` raises and the subsequent `shutdown()` itself
        raises `AttributeError` (uvicorn dereferences `self.servers` even after
        partial bring-up), the original failure must propagate, not the
        shutdown crash that would otherwise mask it."""
        from lilbee.cli.commands.servers import _run_server

        sock = mock.MagicMock()
        sock.getsockname.return_value = ("127.0.0.1", 1234)

        fake_server_obj = mock.MagicMock()
        fake_server_obj.servers = [mock.MagicMock(sockets=[sock])]
        fake_server_obj.startup = mock.AsyncMock()
        fake_server_obj.main_loop = mock.AsyncMock(side_effect=RuntimeError("real failure"))
        fake_server_obj.shutdown = mock.AsyncMock(
            side_effect=AttributeError("'Server' object has no attribute 'servers'")
        )

        fake_config = mock.MagicMock()

        with pytest.raises(RuntimeError, match="real failure"):
            asyncio.run(_run_server(fake_server_obj, fake_config, "127.0.0.1"))

        fake_server_obj.shutdown.assert_awaited_once()


class TestServeSingleton:
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_exits_when_another_server_holds_the_lock(
        self, mock_create_app, mock_run_main, mock_setup_logging
    ):
        from lilbee.runtime.lock import acquire_server_lock

        mock_create_app.return_value = "fake_app"
        holder = acquire_server_lock(cfg.data_dir, timeout=0.1)
        assert holder is not None
        try:
            with mock.patch("lilbee.cli.commands.servers.SERVER_LOCK_TIMEOUT", 0.05):
                result = runner.invoke(app, ["serve"])
        finally:
            holder.release()
        assert result.exit_code == 3
        assert "already running" in result.output
        mock_run_main.assert_not_called()

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_refuses_a_data_directory_that_cannot_lock(
        self, mock_create_app, mock_run_main, mock_setup_logging
    ):
        with mock.patch.object(FileLock, "acquire", side_effect=_no_locks_available()):
            result = runner.invoke(app, ["serve"])

        assert result.exit_code == 3
        assert "does not support file locking" in result.output
        assert "Errno" not in result.output
        mock_run_main.assert_not_called()

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_refuses_a_shared_folder_that_cannot_lock(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        tmp_path,
        monkeypatch,
    ):
        scope = tmp_path / "shared-root"
        monkeypatch.setenv("LILBEE_EXCLUSIVE_SCOPE", str(scope))
        with mock.patch.object(FileLock, "acquire", side_effect=_no_locks_available()):
            result = runner.invoke(app, ["serve"])

        assert result.exit_code == 3
        assert "does not support file locking" in result.output
        assert "shared-root" in result.output
        assert "Errno" not in result.output
        mock_run_main.assert_not_called()

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_releases_the_lock_on_exit(
        self, mock_create_app, mock_run_main, mock_setup_logging
    ):
        from lilbee.runtime.lock import acquire_server_lock

        mock_create_app.return_value = "fake_app"
        result = runner.invoke(app, ["serve"])
        assert result.exit_code == 0
        reacquired = acquire_server_lock(cfg.data_dir, timeout=0.05)
        assert reacquired is not None
        reacquired.release()


class TestServeWatchesTheParent:
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_the_watch_starts_before_the_server_takes_its_lock(
        self, mock_create_app, mock_run_main, mock_setup_logging, monkeypatch
    ):
        from lilbee.app.services import stop_for_parent_death
        from lilbee.cli.commands import servers as commands

        mock_create_app.return_value = "fake_app"
        monkeypatch.setenv("LILBEE_PARENT_PID", "4242")
        order: list[tuple[object, ...]] = []
        take_the_lock = commands.acquire_server_lock

        def locked(*args: object, **kwargs: object) -> object:
            order.append(("lock",))
            return take_the_lock(*args, **kwargs)

        with (
            mock.patch(
                "lilbee.parent_monitor.watch_parent_thread",
                side_effect=lambda pid, on_death: order.append(("watch", pid, on_death)),
            ),
            mock.patch.object(commands, "acquire_server_lock", side_effect=locked),
        ):
            result = runner.invoke(app, ["serve"])

        assert result.exit_code == 0, result.output
        assert order == [("watch", 4242, stop_for_parent_death), ("lock",)]

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_no_watch_starts_without_a_parent_pid(
        self, mock_create_app, mock_run_main, mock_setup_logging, monkeypatch
    ):
        mock_create_app.return_value = "fake_app"
        monkeypatch.delenv("LILBEE_PARENT_PID", raising=False)
        with mock.patch("lilbee.parent_monitor.watch_parent_thread") as watcher:
            result = runner.invoke(app, ["serve"])

        assert result.exit_code == 0, result.output
        watcher.assert_not_called()


class TestServeExclusiveScope:
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_exits_when_the_scope_is_held(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        tmp_path,
        monkeypatch,
    ):
        from lilbee.runtime.lock import acquire_scope_lock

        mock_create_app.return_value = "fake_app"
        scope = tmp_path / "shared-root"
        holder = acquire_scope_lock(scope, tmp_path / "other-vault", timeout=0.1)
        assert holder is not None
        monkeypatch.setenv("LILBEE_EXCLUSIVE_SCOPE", str(scope))
        try:
            with mock.patch("lilbee.cli.commands.servers.SERVER_LOCK_TIMEOUT", 0.05):
                result = runner.invoke(app, ["serve"])
        finally:
            holder.release()
        assert result.exit_code == 3
        assert "already running" in result.output
        # The console hard-wraps at terminal width and a long tmp path can
        # split the dir name across lines; compare with newlines removed.
        assert "other-vault" in result.output.replace("\n", "")
        mock_run_main.assert_not_called()

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_holds_then_releases_the_scope(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        tmp_path,
        monkeypatch,
    ):
        from lilbee.runtime.lock import acquire_scope_lock, read_scope_owner

        mock_create_app.return_value = "fake_app"
        scope = tmp_path / "shared-root"
        monkeypatch.setenv("LILBEE_EXCLUSIVE_SCOPE", str(scope))
        result = runner.invoke(app, ["serve"])
        assert result.exit_code == 0
        assert read_scope_owner(scope) is None
        reacquired = acquire_scope_lock(scope, cfg.data_dir, timeout=0.05)
        assert reacquired is not None
        reacquired.release()


class TestServeScopeReleasedOnDataDirRefusal:
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_data_dir_refusal_frees_the_scope(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        tmp_path,
        monkeypatch,
    ):
        from lilbee.runtime.lock import acquire_scope_lock, acquire_server_lock

        mock_create_app.return_value = "fake_app"
        scope = tmp_path / "shared-root"
        monkeypatch.setenv("LILBEE_EXCLUSIVE_SCOPE", str(scope))
        data_dir_holder = acquire_server_lock(cfg.data_dir, timeout=0.1)
        assert data_dir_holder is not None
        try:
            with mock.patch("lilbee.cli.commands.servers.SERVER_LOCK_TIMEOUT", 0.05):
                result = runner.invoke(app, ["serve"])
        finally:
            data_dir_holder.release()
        assert result.exit_code == 3
        assert "data directory" in result.output
        mock_run_main.assert_not_called()
        # The scope acquired before the refusal must not stay held.
        reacquired = acquire_scope_lock(scope, cfg.data_dir, timeout=0.05)
        assert reacquired is not None
        reacquired.release()


class TestServeExitStatus:
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main")
    @mock.patch("lilbee.server.create_app")
    def test_serve_exits_with_the_status_its_loop_returns(
        self, mock_create_app, mock_run_main, mock_setup_logging
    ):
        """The lock is free afterwards, so the status leaves after the teardown wait."""
        from lilbee.runtime.lock import acquire_server_lock

        def run(coro, *, watched):
            # The server takes its own signals, with a longer deadline than the watch.
            assert watched is False
            coro.close()
            return 143

        mock_create_app.return_value = "fake_app"
        mock_run_main.side_effect = run
        result = runner.invoke(app, ["serve"])
        assert result.exit_code == 143
        reacquired = acquire_server_lock(cfg.data_dir, timeout=0.05)
        assert reacquired is not None
        reacquired.release()

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows delivers no SIGTERM to a handler")
    def test_a_terminate_ends_a_real_server_cleanly_with_the_signal_status(self, tmp_path):
        env = {
            **clean_env(tmp_path),
            "LILBEE_MODELS_DIR": str(tmp_path / "models"),
            "LILBEE_NO_SPLASH": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        with (
            (tmp_path / "out.txt").open("w+", encoding="utf-8") as out,
            (tmp_path / "err.txt").open("w+", encoding="utf-8") as err,
        ):
            server = subprocess.Popen(
                [sys.executable, "-m", "lilbee", "serve", "--port", "0"],
                env=env,
                stdout=out,
                stderr=err,
            )
            try:
                deadline = time.monotonic() + _SERVER_START_TIMEOUT_S
                listening = False
                while not listening and server.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.1)
                    listening = "Listening on" in (tmp_path / "out.txt").read_text(encoding="utf-8")
                assert listening, (tmp_path / "err.txt").read_text(encoding="utf-8")
                server.send_signal(signal.SIGTERM)
                status = server.wait(timeout=_SERVER_STOP_TIMEOUT_S)
            finally:
                if server.poll() is None:
                    server.kill()
                    server.wait()
        stderr = (tmp_path / "err.txt").read_text(encoding="utf-8")
        fault_log = tmp_path / "logs" / "server-fault.log"
        faults = fault_log.read_text(encoding="utf-8") if fault_log.exists() else ""
        # A native abort leaves its reason only here, so a failure prints both.
        assert status == 128 + signal.SIGTERM, f"stderr:\n{stderr}\nfault log:\n{faults}"
        assert "Traceback" not in stderr
        assert "Application shutdown complete." in stderr

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows delivers no SIGTERM to a handler")
    def test_a_terminate_during_a_slow_open_exits_with_the_signal_status_in_time(self, tmp_path):
        """The open waits on the write lock this test holds, so it outlives the exit bound."""
        env = {
            **clean_env(tmp_path),
            "LILBEE_MODELS_DIR": str(tmp_path / "models"),
            "LILBEE_NO_SPLASH": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        lancedb_dir = tmp_path / "data" / "lancedb"
        lancedb_dir.mkdir(parents=True)
        # An older lilbee's crawl file makes the open upgrade, under the write lock.
        (tmp_path / "data" / "crawl_meta.json").write_text("{}", encoding="utf-8")
        held = FileLock(lancedb_dir / ".lock")
        held.acquire()
        err_path = tmp_path / "err.txt"
        try:
            with (
                (tmp_path / "out.txt").open("w+", encoding="utf-8") as out,
                err_path.open("w+", encoding="utf-8") as err,
            ):
                server = subprocess.Popen(
                    [sys.executable, "-m", "lilbee", "serve", "--port", "0"],
                    env=env,
                    stdout=out,
                    stderr=err,
                    stdin=subprocess.DEVNULL,
                )
                try:
                    deadline = time.monotonic() + _SERVER_START_TIMEOUT_S
                    waiting = False
                    while not waiting and server.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.1)
                        waiting = _OPEN_WAITING_LINE in err_path.read_text(encoding="utf-8")
                    assert waiting, err_path.read_text(encoding="utf-8")
                    server.send_signal(signal.SIGTERM)
                    signalled = time.monotonic()
                    status = server.wait(timeout=_SERVER_STOP_TIMEOUT_S)
                    elapsed = time.monotonic() - signalled
                finally:
                    if server.poll() is None:
                        server.kill()
                        server.wait()
        finally:
            held.release()
        stderr = err_path.read_text(encoding="utf-8")
        assert status == 128 + signal.SIGTERM, stderr
        assert elapsed < _TERMINATE_GRACE_S, stderr
        # The exit runs no finalization, and its last lines still reach the log.
        assert "The library is still opening after 5 s" in stderr
        assert stderr.endswith(
            "lilbee: the library is still opening; exiting now. The next start finishes it.\n"
        ), stderr


class TestServeExitsPastARunningOpen:
    @pytest.mark.parametrize(
        ("open_done", "expected_exits"),
        [
            pytest.param(False, [143], id="open-still-running"),
            pytest.param(True, [], id="normal-stop"),
        ],
    )
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main")
    @mock.patch("lilbee.server.create_app")
    def test_serve_ends_the_process_only_while_an_open_runs(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        monkeypatch,
        open_done,
        expected_exits,
    ):
        """The exit comes after the locks are free; a normal stop keeps the normal exit."""
        from lilbee.app import services as services_mod
        from lilbee.cli.commands import servers as servers_mod
        from lilbee.runtime.lock import acquire_server_lock

        def run(coro, **_kwargs):
            coro.close()
            return 143

        exits: list[int] = []

        def record_exit(status: int) -> None:
            # A successor can take the lock by the time the process ends.
            reacquired = acquire_server_lock(cfg.data_dir, timeout=0.05)
            assert reacquired is not None
            reacquired.release()
            exits.append(status)

        mock_create_app.return_value = "fake_app"
        mock_run_main.side_effect = run
        monkeypatch.setattr(services_mod.os, "_exit", record_exit)
        monkeypatch.setattr(services_mod, "wait_for_opens", lambda timeout: open_done)
        monkeypatch.setattr(servers_mod, "exit_if_opens_remain", services_mod.exit_if_opens_remain)
        result = runner.invoke(app, ["serve"])
        assert exits == expected_exits
        assert result.exit_code == 143

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main")
    @mock.patch("lilbee.server.create_app")
    def test_a_serve_test_returns_while_an_open_runs_without_its_own_patch(
        self, mock_create_app, mock_run_main, mock_setup_logging, monkeypatch
    ):
        """The autouse guard keeps the real process exit out of a CliRunner serve test."""
        from lilbee.app import services as services_mod

        def run(coro, **_kwargs):
            coro.close()
            return 0

        def forbidden(status: int) -> None:
            raise AssertionError("the test reached the real process exit")

        mock_create_app.return_value = "fake_app"
        mock_run_main.side_effect = run
        monkeypatch.setattr(services_mod.os, "_exit", forbidden)
        monkeypatch.setattr(services_mod, "wait_for_opens", lambda timeout: False)
        result = runner.invoke(app, ["serve"])
        assert result.exit_code == 0

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main")
    @mock.patch("lilbee.server.create_app")
    def test_serve_runs_the_open_exit_when_the_loop_raises(
        self, mock_create_app, mock_run_main, mock_setup_logging, monkeypatch, caplog
    ):
        """A raising run still ends the process while an open runs, and the error is logged."""
        from lilbee.cli.commands import servers as servers_mod

        def run(coro, **_kwargs):
            coro.close()
            raise RuntimeError("the loop failed")

        exits: list[int] = []
        mock_create_app.return_value = "fake_app"
        mock_run_main.side_effect = run
        monkeypatch.setattr(servers_mod, "exit_if_opens_remain", exits.append)
        with caplog.at_level("ERROR"):
            result = runner.invoke(app, ["serve"])
        assert exits == [1]
        assert isinstance(result.exception, RuntimeError)
        assert "the loop failed" in caplog.text

    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main")
    @mock.patch("lilbee.server.create_app")
    def test_serve_ends_a_ctrl_c_with_the_shell_status_while_an_open_runs(
        self, mock_create_app, mock_run_main, mock_setup_logging, monkeypatch
    ):
        """The open exit ends the process before the interrupt does, so it carries 130."""
        from lilbee.cli.commands import servers as servers_mod

        def run(coro, **_kwargs):
            coro.close()
            raise KeyboardInterrupt

        exits: list[int] = []
        mock_create_app.return_value = "fake_app"
        mock_run_main.side_effect = run
        monkeypatch.setattr(servers_mod, "exit_if_opens_remain", exits.append)
        result = runner.invoke(app, ["serve"])
        assert exits == [130]
        assert result.exit_code == 130


class TestServeHoldsLocksThroughTeardown:
    @mock.patch("lilbee.cli.commands.servers.wait_for_hard_exit_teardown")
    @mock.patch("lilbee.cli.commands.servers.setup_server_logging")
    @mock.patch("lilbee.cli.commands.servers.run_main", side_effect=_close_coro)
    @mock.patch("lilbee.server.create_app")
    def test_serve_waits_out_a_signal_teardown_before_releasing(
        self,
        mock_create_app,
        mock_run_main,
        mock_setup_logging,
        mock_wait,
    ):
        from lilbee.runtime.lock import acquire_server_lock

        mock_create_app.return_value = "fake_app"
        order: list[str] = []
        mock_wait.side_effect = lambda: order.append("teardown-joined")
        # The lock must still be HELD when the teardown wait runs; prove it by
        # failing a re-acquire inside the wait itself.
        original_side_effect = mock_wait.side_effect

        def wait_and_probe():
            original_side_effect()
            assert acquire_server_lock(cfg.data_dir, timeout=0.05) is None

        mock_wait.side_effect = wait_and_probe

        result = runner.invoke(app, ["serve"])
        assert result.exit_code == 0
        assert order == ["teardown-joined"]
        # And after serve returns, the lock is free for a successor.
        reacquired = acquire_server_lock(cfg.data_dir, timeout=0.05)
        assert reacquired is not None
        reacquired.release()


def test_the_shutdown_answers_the_callers_that_wait_on_the_provider() -> None:
    from lilbee.cli.commands.servers import _run_server

    fake_server = mock.MagicMock()
    fake_server.servers = []
    fake_server.startup = mock.AsyncMock()
    fake_server.main_loop = mock.AsyncMock()
    fake_server.shutdown = mock.AsyncMock()
    services = mock.MagicMock()
    with mock.patch("lilbee.app.services.peek_services", return_value=services):
        asyncio.run(_run_server(fake_server, mock.MagicMock(), "127.0.0.1"))
    services.provider.stop_waiting.assert_called_once_with()
