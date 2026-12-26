"""Status surfaces show the served chat context and the reason it was lowered."""

from __future__ import annotations

import http.server
import json
import os
import threading
from unittest.mock import MagicMock, patch

from rich.text import Text

from lilbee.app import status as status_mod
from lilbee.app.services import set_services
from lilbee.app.status import StatusConfig, StatusResult, chat_ctx_display
from lilbee.cli.helpers import render_status_result
from lilbee.cli.launchers import server as launcher_server
from lilbee.providers.fleet import swap_manager as sm
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import CtxLimit, CtxStep, InstanceLaunch
from lilbee.providers.roles import WorkerRole
from tests.conftest import make_mock_services

TRAINED = CtxStep(CtxLimit.TRAINED_WINDOW, 32768)
TRAINED_TEXT = "The model was trained for a 32768-token window."


def _launch(role: WorkerRole = WorkerRole.CHAT, ctx: int = 32768, steps=(TRAINED,)):
    return InstanceLaunch(
        role=role, argv=[], env_overrides={}, model="m.gguf", ctx=ctx, ctx_steps=steps
    )


def _state(*launches: InstanceLaunch) -> sm.SwapState:
    return sm.SwapState(
        pid=1, pgid=None, proxy_port=1, launches=tuple(item.to_state() for item in launches)
    )


class TestRecordedChatLaunch:
    def test_an_answering_engine_gives_its_chat_launch(self, tmp_path, monkeypatch) -> None:
        state = _state(_launch(WorkerRole.EMBED, ctx=512, steps=()), _launch())
        monkeypatch.setattr(
            sm, "recorded_states", lambda _d, group: [state] if group is SwapGroup.CHAT else []
        )
        monkeypatch.setattr(sm, "engine_readiness", lambda _s, *, now: sm.EngineReadiness.READY)
        launch = sm.recorded_chat_launch(tmp_path)
        assert launch is not None
        assert (launch.role, launch.ctx, launch.ctx_steps) == (WorkerRole.CHAT, 32768, (TRAINED,))

    def test_the_co_tenant_group_is_read_too(self, tmp_path, monkeypatch) -> None:
        state = _state(_launch())
        monkeypatch.setattr(
            sm, "recorded_states", lambda _d, group: [state] if group is SwapGroup.CO_TENANT else []
        )
        monkeypatch.setattr(sm, "engine_readiness", lambda _s, *, now: sm.EngineReadiness.IDLE)
        assert sm.recorded_chat_launch(tmp_path) is not None

    def test_a_record_that_does_not_answer_is_skipped(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(sm, "recorded_states", lambda _d, _g: [_state(_launch())])
        monkeypatch.setattr(sm, "engine_readiness", lambda _s, *, now: None)
        assert sm.recorded_chat_launch(tmp_path) is None

    def test_a_record_that_never_loaded_is_not_served(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(sm, "recorded_states", lambda _d, _g: [_state(_launch())])
        monkeypatch.setattr(sm, "engine_readiness", lambda _s, *, now: sm.EngineReadiness.FAILED)
        assert sm.recorded_chat_launch(tmp_path) is None

    def test_an_engine_with_no_chat_launch_gives_none(self, tmp_path, monkeypatch) -> None:
        state = _state(_launch(WorkerRole.EMBED, ctx=512, steps=()))
        monkeypatch.setattr(sm, "recorded_states", lambda _d, _g: [state])
        monkeypatch.setattr(sm, "engine_readiness", lambda _s, *, now: sm.EngineReadiness.READY)
        assert sm.recorded_chat_launch(tmp_path) is None

    def test_a_silent_record_ahead_of_an_answering_one_is_passed_over(
        self, tmp_path, monkeypatch
    ) -> None:
        silent, answering = _state(_launch(ctx=4096)), _state(_launch())
        monkeypatch.setattr(
            sm,
            "recorded_states",
            lambda _d, group: [silent, answering] if group is SwapGroup.CHAT else [],
        )
        monkeypatch.setattr(
            sm,
            "engine_readiness",
            lambda s, *, now: None if s is silent else sm.EngineReadiness.READY,
        )
        launch = sm.recorded_chat_launch(tmp_path)
        assert launch is not None and launch.ctx == 32768

    def test_a_failed_chat_record_still_reads_the_co_tenant_group(
        self, tmp_path, monkeypatch
    ) -> None:
        failed, co_tenant = _state(_launch(ctx=4096)), _state(_launch())
        monkeypatch.setattr(
            sm,
            "recorded_states",
            lambda _d, group: [failed] if group is SwapGroup.CHAT else [co_tenant],
        )
        monkeypatch.setattr(
            sm,
            "engine_readiness",
            lambda s, *, now: (
                sm.EngineReadiness.FAILED if s is failed else sm.EngineReadiness.READY
            ),
        )
        launch = sm.recorded_chat_launch(tmp_path)
        assert launch is not None and launch.ctx == 32768

    def test_a_foreign_launch_item_is_passed_over(self, tmp_path, monkeypatch) -> None:
        state = sm.SwapState(
            pid=1, pgid=None, proxy_port=1, launches=({"role": "bogus"}, _launch().to_state())
        )
        monkeypatch.setattr(sm, "recorded_states", lambda _d, _g: [state])
        monkeypatch.setattr(sm, "engine_readiness", lambda _s, *, now: sm.EngineReadiness.READY)
        launch = sm.recorded_chat_launch(tmp_path)
        assert launch is not None and launch.ctx == 32768


class _Proxy:
    """A local server that answers GET /running as the engine proxy does."""

    def __init__(self) -> None:
        body = json.dumps({"running": [{"model": "chat.gguf", "state": "ready"}]}).encode()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _provider(ctx: int | None, steps: tuple[CtxStep, ...] = ()) -> MagicMock:
    provider = MagicMock()
    provider.served_chat_ctx.return_value = ctx
    provider.served_chat_ctx_steps.return_value = steps
    return provider


class TestServedChatContext:
    def test_this_process_own_engine_answers_first(self) -> None:
        set_services(make_mock_services(provider=_provider(16384, (TRAINED,))))
        with patch.object(status_mod, "recorded_chat_launch") as slot:
            assert status_mod.served_chat_context() == (16384, (TRAINED,))
        slot.assert_not_called()
        set_services(None)

    def test_a_process_with_no_engine_reads_the_recorded_launch(self) -> None:
        set_services(make_mock_services(provider=_provider(None)))
        with patch.object(status_mod, "recorded_chat_launch", return_value=_launch()):
            assert status_mod.served_chat_context() == (32768, (TRAINED,))
        set_services(None)

    def test_a_record_with_no_window_shows_nothing(self) -> None:
        set_services(make_mock_services(provider=_provider(None)))
        with patch.object(status_mod, "recorded_chat_launch", return_value=_launch(ctx=0)):
            assert status_mod.served_chat_context() is None
        set_services(None)

    def test_no_recorded_engine_shows_nothing(self) -> None:
        set_services(make_mock_services(provider=_provider(None)))
        with patch.object(status_mod, "recorded_chat_launch", return_value=None):
            assert status_mod.served_chat_context() is None
        set_services(None)

    def test_the_provider_context_alone_never_reads_the_slot(self) -> None:
        set_services(make_mock_services(provider=_provider(None)))
        with patch.object(status_mod, "recorded_chat_launch") as slot:
            assert status_mod.provider_chat_context() is None
        slot.assert_not_called()
        set_services(None)

    def test_a_real_slot_record_is_read_through_the_engine_dir(self, tmp_path, monkeypatch) -> None:
        """The record the writer stores is the record the reader finds, with no patched step."""
        slot = tmp_path / "slot"
        slot.mkdir()
        monkeypatch.setenv("LILBEE_ENGINE_DIR", str(slot))
        proxy = _Proxy()
        try:
            mgr = sm.SwapManager(slot, SwapGroup.CHAT)
            mgr._proc = type("P", (), {"pid": os.getpid()})()
            mgr._port = proxy.port
            mgr._member_ports = [proxy.port]
            mgr._launches_payload = [_launch().to_state()]
            mgr._write_state()
            set_services(make_mock_services(provider=_provider(None)))
            assert status_mod.served_chat_context() == (32768, (TRAINED,))
        finally:
            proxy.close()
            set_services(None)


def _result(**fields) -> StatusResult:
    return StatusResult(
        document_count=0,
        config=StatusConfig(
            documents_dir="docs", data_dir="data", chat_model="c", embedding_model="e"
        ),
        sources=[],
        total_chunks=0,
        **fields,
    )


def _plain(result: StatusResult) -> str:
    lines = render_status_result(result)
    return "\n".join(r.plain if isinstance(r, Text) else str(r) for r in lines)


class TestRenderedStatus:
    def test_the_number_and_the_reason_share_a_line(self) -> None:
        text = _plain(_result(chat_ctx=32768, chat_ctx_steps=[TRAINED]))
        assert f"Chat context: 32768 tokens. {TRAINED_TEXT}" in text

    def test_a_window_nothing_lowered_shows_the_number_alone(self) -> None:
        text = _plain(_result(chat_ctx=65536, chat_ctx_steps=[]))
        assert "65536 tokens" in text
        assert "trained for" not in text

    def test_a_record_with_no_steps_shows_the_number_and_no_reason(self) -> None:
        text = _plain(_result(chat_ctx=32768))
        assert "32768 tokens" in text
        assert "trained for" not in text

    def test_no_engine_shows_no_context_line(self) -> None:
        assert "Chat context" not in _plain(_result())

    def test_the_display_names_each_step(self) -> None:
        steps = (TRAINED, CtxStep(CtxLimit.LOAD_RETRY, 1))
        shown = chat_ctx_display(16384, steps)
        assert shown.startswith("16384 tokens. " + TRAINED_TEXT)
        assert "halved 1 time(s)" in shown


class TestGatherStatusFields:
    def _gather(self, served):
        store = MagicMock()
        from lilbee.data.store import SourceSummary

        store.source_summary.return_value = SourceSummary(0, 0, {}, [])
        store.partly_read_sources.return_value = ({}, 0)
        store.get_meta.return_value = None
        store.held_records.return_value = {}
        set_services(make_mock_services(store=store))
        try:
            with (
                patch.object(status_mod, "served_chat_context", return_value=served),
                patch.object(status_mod, "serving_roles", return_value=[]),
            ):
                return status_mod.gather_status()
        finally:
            set_services(None)

    def test_the_served_window_and_its_reason_are_carried(self) -> None:
        result = self._gather((32768, (TRAINED,)))
        assert (result.chat_ctx, result.chat_ctx_steps, result.chat_ctx_reason) == (
            32768,
            [TRAINED],
            TRAINED_TEXT,
        )

    def test_a_window_nothing_lowered_has_empty_steps_and_no_reason(self) -> None:
        result = self._gather((65536, ()))
        assert (result.chat_ctx, result.chat_ctx_steps, result.chat_ctx_reason) == (65536, [], None)

    def test_no_engine_leaves_all_three_out_of_the_json(self) -> None:
        dumped = self._gather(None).model_dump(exclude_none=True)
        assert not [key for key in dumped if key.startswith("chat_ctx")]

    async def test_the_http_status_route_carries_them(self) -> None:
        from lilbee.server import handlers

        result = _result(chat_ctx=32768, chat_ctx_steps=[TRAINED], chat_ctx_reason=TRAINED_TEXT)
        with patch("lilbee.server.handlers.gather_status", return_value=result):
            response = await handlers.status()
        assert response.chat_ctx == 32768
        assert response.chat_ctx_steps == [TRAINED]
        assert response.chat_ctx_reason == TRAINED_TEXT


class TestTuiStatusLine:
    def test_the_config_section_shows_the_number_and_the_reason(self) -> None:
        from lilbee.cli.tui.screens import status as screen

        with (
            patch.object(screen, "provider_chat_context", return_value=(32768, (TRAINED,))),
            patch.object(screen, "serving_roles", return_value=[]),
            patch.object(screen, "get_services"),
        ):
            plain = screen._build_config_content(screen._read_runtime()).plain
        assert f"32768 tokens. {TRAINED_TEXT}" in plain

    def test_the_config_section_shows_no_line_without_an_engine(self) -> None:
        from lilbee.cli.tui.screens import status as screen

        with (
            patch.object(screen, "provider_chat_context", return_value=None),
            patch.object(screen, "serving_roles", return_value=[]),
            patch.object(screen, "get_services"),
        ):
            content = screen._build_config_content(screen._read_runtime())
        assert "Chat context" not in content.plain


class TestLauncherWarning:
    def _warn(self, monkeypatch, capsys, body, planned=None) -> str:
        monkeypatch.setattr(launcher_server, "_probe_health", lambda _port: body)
        monkeypatch.setattr(launcher_server, "planned_chat_ctx", lambda: planned)
        monkeypatch.setattr(launcher_server.cfg, "chat_n_ctx_target", 65536, raising=False)
        launcher_server.client_chat_ctx(1)
        return " ".join(capsys.readouterr().err.split())

    def test_a_recorded_reason_replaces_the_guess(self, monkeypatch, capsys) -> None:
        err = self._warn(monkeypatch, capsys, {"chat_ctx": 32768, "chat_ctx_reason": TRAINED_TEXT})
        assert TRAINED_TEXT in err
        assert "Either the model was trained" not in err

    def test_no_recorded_reason_keeps_the_guess(self, monkeypatch, capsys) -> None:
        err = self._warn(monkeypatch, capsys, {"chat_ctx": 32768})
        assert "Either the model was trained on a smaller window" in err

    def test_a_planned_window_has_no_reason_and_keeps_the_guess(self, monkeypatch, capsys) -> None:
        err = self._warn(monkeypatch, capsys, None, planned=16384)
        assert "Either the model was trained on a smaller window" in err

    def test_the_reason_reader_ignores_an_empty_or_missing_value(self, monkeypatch) -> None:
        for body in (None, {}, {"chat_ctx_reason": ""}, {"chat_ctx_reason": 3}):
            monkeypatch.setattr(launcher_server, "_probe_health", lambda _p, b=body: b)
            assert launcher_server.served_chat_reason(1) is None
        monkeypatch.setattr(
            launcher_server, "_probe_health", lambda _p: {"chat_ctx_reason": TRAINED_TEXT}
        )
        assert launcher_server.served_chat_reason(1) == TRAINED_TEXT


class TestAgentConfigWarning:
    def test_a_recorded_reason_replaces_the_guess(self, monkeypatch, capsys) -> None:
        from lilbee.cli.commands import agent_config

        monkeypatch.setattr(agent_config, "served_chat_reason", lambda _p: TRAINED_TEXT)
        agent_config._warn_on_small_agent_window(2048, 1)
        err = " ".join(capsys.readouterr().err.split())
        assert err.endswith(f"again. {TRAINED_TEXT}")

    def test_no_reason_keeps_the_guess(self, monkeypatch, capsys) -> None:
        from lilbee.cli.commands import agent_config

        monkeypatch.setattr(agent_config, "served_chat_reason", lambda _p: None)
        agent_config._warn_on_small_agent_window(2048, 1)
        assert "trained context or device memory is the limit" in capsys.readouterr().err

    def test_a_window_above_the_floor_never_probes(self, monkeypatch) -> None:
        from lilbee.app.agent_configs.window import AGENT_CHAT_CTX_FLOOR
        from lilbee.cli.commands import agent_config

        probe = MagicMock()
        monkeypatch.setattr(agent_config, "served_chat_reason", probe)
        agent_config._warn_on_small_agent_window(AGENT_CHAT_CTX_FLOOR, 1)
        probe.assert_not_called()
