"""The status screen renders the served chat context and its reason at a named size."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from textual.widgets import Static

from lilbee.app.services import set_services
from lilbee.cli.tui.screens import status as status_screen
from lilbee.cli.tui.screens.status import StatusScreen
from lilbee.data.store import SourceSummary
from lilbee.providers.base import LLMProvider
from lilbee.providers.fleet.launch import CtxLimit, CtxStep
from tests._async_wait import wait_for_widget, wait_until
from tests._lilbee_app_test_host import LilbeeAppHost
from tests.conftest import make_mock_services

_STEPS = (CtxStep(CtxLimit.NPU_CAP, 512),)
_REASON = "The NPU engine runs a 512-token context, its own limit."


class _StatusApp(LilbeeAppHost):
    CSS = ""

    def on_mount(self) -> None:
        self.push_screen(StatusScreen())


@pytest.fixture(autouse=True)
def _services(monkeypatch):
    monkeypatch.setattr(status_screen, "held_out_sources", lambda: ([], 0))
    provider = MagicMock(spec=LLMProvider)
    provider.role_ready.return_value = True
    provider.served_chat_ctx.return_value = 512
    provider.served_chat_slots.return_value = 1
    provider.served_chat_ctx_steps.return_value = _STEPS
    provider.chat_prefill_progress.return_value = None
    provider.embed_train_window.return_value = None
    provider.max_concurrent_chats.return_value = 1
    store = MagicMock()
    store.source_summary.return_value = SourceSummary(0, 0, {}, [])
    store.partly_read_sources.return_value = ({}, 0)
    store.get_meta.return_value = None
    store.held_records.return_value = {}
    store.get_sources.return_value = []
    store.count_sources.return_value = 0
    store.upgrade_progress.return_value = None
    store.index_mismatch.return_value = None
    store.embedding_mismatch.return_value = None
    store.canary_mismatch.return_value = None
    store.chunk_drift.return_value = []
    store.has_chunks.return_value = True
    store.entity_schema_state.return_value = None
    set_services(make_mock_services(store=store, provider=provider))
    yield
    set_services(None)


def _plain(widget: Static) -> str:
    content = widget.content if hasattr(widget, "content") else widget.renderable
    return getattr(content, "plain", None) or str(content)


@pytest.mark.parametrize("columns", [120, 60])
async def test_the_status_screen_shows_the_number_and_the_reason(columns: int) -> None:
    app = _StatusApp()
    async with app.run_test(size=(columns, 40)) as pilot:
        widget = await wait_for_widget(pilot, app, "#config-info", Static)
        assert await wait_until(pilot, lambda: "Chat context" in _plain(widget), timeout=5.0)
        shown = " ".join(_plain(widget).split())
    assert f"512 tokens. {_REASON}" in shown
