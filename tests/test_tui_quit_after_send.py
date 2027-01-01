"""A quit right after a message is sent ends the app with no error."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from lilbee.app.services import set_services
from lilbee.cli.tui.app import LilbeeApp
from lilbee.cli.tui.screens.chat import ChatScreen
from tests._lilbee_app_test_host import await_chat, send_key_burst
from tests.conftest import make_mock_services


@pytest.fixture(autouse=True)
def _chat_setup():
    set_services(make_mock_services())
    with (
        patch("lilbee.cli.tui.app.chat_ready", return_value=True),
        patch("lilbee.cli.tui.app.embedding_ready", return_value=True),
        patch("lilbee.cli.tui.screens.chat.ChatScreen._embedding_ready", return_value=False),
        patch("lilbee.cli.tui.widgets.model_bar.ModelBar.on_mount"),
    ):
        yield
    set_services(None)


@pytest.mark.parametrize("keys_first", [True, False], ids=["keys-wait", "exit"])
async def test_a_quit_as_the_message_is_sent_raises_nothing(
    monkeypatch: pytest.MonkeyPatch, keys_first: bool
) -> None:
    app = LilbeeApp()
    send = ChatScreen._send_message
    sent: list[str] = []

    def send_then_quit(screen: ChatScreen, text: str) -> None:
        # The quit arrives before the new answer bubble has mounted.
        if keys_first:
            send_key_burst(app, "ctrl+c", "ctrl+c")
        send(screen, text)
        sent.append(text)
        if not keys_first:
            app.exit()

    monkeypatch.setattr(ChatScreen, "_send_message", send_then_quit)
    async with app.run_test(size=(120, 40)) as pilot:
        await await_chat(app, pilot)
        await pilot.press("h", "i", "enter")
        await pilot.pause()
    assert sent == ["hi"]
    assert app.return_code == 0
