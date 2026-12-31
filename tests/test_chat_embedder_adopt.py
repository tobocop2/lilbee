"""Tests for the TUI embedder-adopt flow.

When a query hits a downloaded index built with a different embedder, the
chat screen offers to adopt that embedder (same dim) instead of failing with
a generic stream error, and explains the rebuild path when the dims differ.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.messages import in_app
from lilbee.cli.tui.screens.chat import ChatScreen, _Turn
from lilbee.data.store import EmbeddingModelMismatchError

_PRUNE_WINDOW = 4096
_PRUNE_QUESTION = {"role": "user", "content": "q"}
_KANJI_PER_TURN = 100
# Each turn is 100 tokens by the kanji count, 300 by the bytes bound: 20 and 6 fit the share.
_KANJI_FIT_BY_COUNT = 20
_KANJI_FIT_BY_BOUND = 6


def _kanji_count(text: str, cancel: object = None) -> int:
    """One token per kanji; digits, spaces and line breaks cost nothing."""
    return text.count("京")


def _kanji_turns(total: int = 40) -> list[dict[str, str]]:
    return [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"{i} " + "京" * _KANJI_PER_TURN,
        }
        for i in range(total)
    ]


def _mismatch(*, dims_match: bool = True) -> EmbeddingModelMismatchError:
    return EmbeddingModelMismatchError(
        persisted_model="orgA/repoA/built.gguf",
        persisted_dim=768,
        current_model="orgB/repoB/configured.gguf",
        current_dim=768 if dims_match else 384,
    )


def _bare_screen() -> ChatScreen:
    screen = ChatScreen.__new__(ChatScreen)
    screen.notify = MagicMock()  # type: ignore[method-assign]
    return screen


@contextmanager
def _fake_app():
    """Patch the read-only ``app`` property so detached screens can push modals."""
    app = MagicMock()
    with patch.object(ChatScreen, "app", new_callable=PropertyMock, return_value=app):
        yield app


class TestEngineChangedMessage:
    """An engine change shows its message and opens no adopt dialog."""

    def test_the_message_is_shown_and_no_dialog_opens(self):
        from lilbee.data.store import EmbeddingEngineChangedError

        screen = _bare_screen()
        widget = MagicMock()
        error = EmbeddingEngineChangedError(model="m", dim=8, distance=0.2, verified=True)

        with _fake_app() as app:
            screen._on_embedding_mismatch(error, "q", widget)

        widget.append_content.assert_called_once_with(in_app(str(error)))
        app.push_screen.assert_not_called()


class TestStreamResponseDispatch:
    """The stream body routes an embedder mismatch to the adopt prompt and any
    other error to the generic stream-error message."""

    def _screen(self):
        screen = _bare_screen()
        screen._history = [{"role": "user", "content": "q"}]
        # __new__ skips __init__, so state the stream body reads must be supplied
        # here: _compact_history reads the rolling summary before building a prompt.
        screen._summary = ""
        screen._history_lock = MagicMock()
        screen._history_lock.__enter__ = MagicMock(return_value=None)
        screen._history_lock.__exit__ = MagicMock(return_value=False)
        screen._on_embedding_mismatch = MagicMock()  # type: ignore[method-assign]
        screen._save_turn = MagicMock()  # type: ignore[method-assign]
        # The engine wait is its own unit (test_chat_startup_gating); here the
        # engine is ready so the dispatch under test runs unconditionally.
        screen._await_chat_engine = MagicMock(return_value=True)  # type: ignore[method-assign]
        # Admission is its own unit (test_chat_turn_admission); here the turn is admitted.
        screen._admit_turn_from_thread = MagicMock(return_value=True)  # type: ignore[method-assign]
        return screen

    def test_mismatch_routes_to_adopt_prompt(self):
        screen = self._screen()
        widget = MagicMock()
        services = MagicMock()
        services.searcher.ask_stream.side_effect = _mismatch()
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", widget, 0, None, "both"), None)
        screen._on_embedding_mismatch.assert_called_once()
        widget.append_content.assert_not_called()

    def test_failed_engine_wait_skips_the_ask_and_still_finalizes(self):
        screen = self._screen()
        screen._await_chat_engine = MagicMock(return_value=False)  # type: ignore[method-assign]
        widget = MagicMock()
        services = MagicMock()
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", widget, 0, None, "both"), None)
        services.searcher.ask_stream.assert_not_called()
        screen._save_turn.assert_called_once()

    def test_a_dropped_connection_reads_as_a_dropped_connection(self):
        """A severed engine socket (quit mid-answer, engine death) must not
        surface the OS error text (WinError 10054) in the answer bubble."""
        screen = self._screen()
        widget = MagicMock()
        services = MagicMock()
        services.searcher.ask_stream.side_effect = ConnectionResetError(
            10054, "An existing connection was forcibly closed by the remote host"
        )
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", widget, 0, None, "both"), None)
        rendered = " ".join(str(c.args) for c in widget.append_content.call_args_list)
        assert "forcibly closed" not in rendered
        assert msg.STREAM_DISCONNECTED.strip("\n") in rendered

    def test_cut_stream_shows_the_plain_message(self):
        from lilbee.providers.fleet.client import StreamInterruptedError

        screen = self._screen()
        widget = MagicMock()
        services = MagicMock()
        services.searcher.ask_stream.side_effect = StreamInterruptedError()
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", widget, 0, None, "both"), None)
        rendered = " ".join(str(c.args) for c in widget.append_content.call_args_list)
        assert "model server stopped answering" in rendered
        assert "Send your message again" in rendered

    def test_the_history_share_is_fitted_by_the_chat_engine_count(self, monkeypatch):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_n_ctx_target", 2048)
        screen = self._screen()
        turns = [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}" + "東京" * 100}
            for i in range(12)
        ]
        screen._history = [*turns, {"role": "user", "content": "q"}]
        services = MagicMock()
        services.provider.count_chat_text_tokens.return_value = 100
        services.searcher.ask_stream.side_effect = RuntimeError("stop")
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", MagicMock(), 0, None, "both"), None)
        sent = services.searcher.ask_stream.call_args.kwargs["history"]
        assert len(sent) > 2
        assert sent == turns[-len(sent) :]
        services.provider.count_chat_text_tokens.assert_called()

    def _send_through_the_prune(self, monkeypatch, turns, count):
        """Run the real stream body, prune included, up to the ask."""
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "chat_n_ctx_target", _PRUNE_WINDOW)
        monkeypatch.setattr(cfg, "chat_compaction", False)
        screen = self._screen()
        screen._conversation_generation = 0
        screen._on_history_trimmed = MagicMock()  # type: ignore[method-assign]
        screen._history = [*turns, _PRUNE_QUESTION]
        services = MagicMock()
        services.provider.count_chat_text_tokens.side_effect = count
        services.searcher.ask_stream.side_effect = RuntimeError("stop")
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", MagicMock(), 0, None, "both"), None)
        return screen, services.searcher.ask_stream.call_args.kwargs["history"]

    def test_the_chat_screen_sends_every_cjk_turn_the_engine_count_fits(self, monkeypatch):
        turns = _kanji_turns()
        _screen, sent = self._send_through_the_prune(monkeypatch, turns, _kanji_count)
        assert sent == turns[-_KANJI_FIT_BY_COUNT:]

    def test_the_chat_screen_prune_leaves_exactly_the_turns_it_sends(self, monkeypatch):
        turns = _kanji_turns()
        screen, sent = self._send_through_the_prune(monkeypatch, turns, _kanji_count)
        assert screen._history == [*sent, _PRUNE_QUESTION]
        assert len(screen._history) == _KANJI_FIT_BY_COUNT + 1
        screen._on_history_trimmed.assert_called_once_with(len(turns) - _KANJI_FIT_BY_COUNT)

    def test_the_chat_screen_prune_keeps_the_bound_fit_with_no_engine_count(self, monkeypatch):
        turns = _kanji_turns()
        screen, sent = self._send_through_the_prune(monkeypatch, turns, lambda text, cancel: None)
        assert sent == turns[-_KANJI_FIT_BY_BOUND:]
        assert screen._history == [*sent, _PRUNE_QUESTION]

    def test_other_error_shows_stream_error(self):
        screen = self._screen()
        widget = MagicMock()
        services = MagicMock()
        services.searcher.ask_stream.side_effect = RuntimeError("kaboom")
        with (
            patch("lilbee.cli.tui.screens.chat.get_services", return_value=services),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_stream_response(_Turn("q", widget, 0, None, "both"), None)
        screen._on_embedding_mismatch.assert_not_called()
        assert any("kaboom" in str(c.args) for c in widget.append_content.call_args_list)


class TestOnEmbeddingMismatch:
    def test_adoptable_pushes_confirm_and_notes(self):
        screen = _bare_screen()
        widget = MagicMock()
        with _fake_app() as app:
            screen._on_embedding_mismatch(_mismatch(), "what is X?", widget)
        widget.append_content.assert_called_once()
        assert "orgA/repoA/built.gguf" in widget.append_content.call_args.args[0]
        app.push_screen.assert_called_once()

    def test_dim_incompatible_explains_rebuild_no_prompt(self):
        screen = _bare_screen()
        widget = MagicMock()
        with _fake_app() as app:
            screen._on_embedding_mismatch(_mismatch(dims_match=False), "q", widget)
        assert "768" in widget.append_content.call_args.args[0]
        app.push_screen.assert_not_called()


class TestOnAdoptConfirm:
    def test_cancel_notifies_and_does_not_retry(self):
        screen = _bare_screen()
        screen._adopt_and_retry = MagicMock()  # type: ignore[method-assign]
        screen._on_adopt_confirm(False, "orgA/repoA/built.gguf", "q")
        screen.notify.assert_called_once_with(msg.EMBED_ADOPT_CANCELLED)
        screen._adopt_and_retry.assert_not_called()

    def test_confirm_kicks_off_adopt_and_retry(self):
        screen = _bare_screen()
        screen._adopt_and_retry = MagicMock()  # type: ignore[method-assign]
        screen._on_adopt_confirm(True, "orgA/repoA/built.gguf", "q")
        screen._adopt_and_retry.assert_called_once_with("orgA/repoA/built.gguf", "q")


class TestDoAdoptAndRetry:
    def test_success_adopts_then_resends(self):
        screen = _bare_screen()
        screen._send_message = MagicMock()  # type: ignore[method-assign]
        with (
            patch(
                "lilbee.app.models.adopt_embedder",
                return_value=MagicMock(reindex_required=False, warning=None),
            ) as adopt,
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_adopt_and_retry("orgA/repoA/built.gguf", "q")
        adopt.assert_called_once_with("orgA/repoA/built.gguf")
        screen._send_message.assert_called_once_with("q")

    def test_the_download_warning_is_shown_after_the_adopt(self):
        screen = _bare_screen()
        screen._send_message = MagicMock()  # type: ignore[method-assign]
        no_engine = "No engine loads this model."
        with (
            patch(
                "lilbee.app.models.adopt_embedder",
                return_value=MagicMock(reindex_required=False, warning=no_engine),
            ),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_adopt_and_retry("orgA/repoA/built.gguf", "q")
        warned = [c for c in screen.notify.call_args_list if c.kwargs.get("severity") == "warning"]
        assert [c.args[0] for c in warned] == [no_engine]

    def test_no_warning_means_no_warning_toast(self):
        screen = _bare_screen()
        screen._send_message = MagicMock()  # type: ignore[method-assign]
        with (
            patch(
                "lilbee.app.models.adopt_embedder",
                return_value=MagicMock(reindex_required=False, warning=None),
            ),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_adopt_and_retry("orgA/repoA/built.gguf", "q")
        assert not [c for c in screen.notify.call_args_list if c.kwargs.get("severity")]

    def test_an_index_that_still_mismatches_offers_a_rebuild_and_does_not_resend(self):
        screen = _bare_screen()
        screen._send_message = MagicMock()  # type: ignore[method-assign]
        fake_app = MagicMock()
        with (
            patch(
                "lilbee.app.models.adopt_embedder",
                return_value=MagicMock(reindex_required=True, warning=None),
            ),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
            patch.object(type(screen), "app", new_callable=PropertyMock, return_value=fake_app),
        ):
            screen._do_adopt_and_retry("orgA/repoA/built.gguf", "q")
        fake_app.offer_rebuild.assert_called_once_with(msg.SETTINGS_REINDEX_MESSAGE)
        screen._send_message.assert_not_called()

    def test_failure_notifies_and_does_not_resend(self):
        screen = _bare_screen()
        screen._send_message = MagicMock()  # type: ignore[method-assign]
        with (
            patch("lilbee.app.models.adopt_embedder", side_effect=RuntimeError("boom")),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_adopt_and_retry("orgA/repoA/built.gguf", "q")
        screen._send_message.assert_not_called()
        assert any("boom" in str(c.args) for c in screen.notify.call_args_list)

    def test_the_no_engine_notice_of_an_installed_embedder_is_shown(self):
        screen = _bare_screen()
        screen._send_message = MagicMock()  # type: ignore[method-assign]
        notice = "No installed engine loads this model."
        manager = MagicMock()
        manager.is_installed.return_value = True
        update = SimpleNamespace(reindex_required=False, warnings=(notice,))
        services = SimpleNamespace(model_manager=manager)
        with (
            patch("lilbee.app.models.get_services", return_value=services),
            patch("lilbee.app.settings.apply_settings_update", return_value=update),
            patch(
                "lilbee.cli.tui.screens.chat.call_from_thread",
                side_effect=lambda _node, fn, *a, **k: fn(*a, **k),
            ),
        ):
            screen._do_adopt_and_retry("orgA/repoA/built.gguf", "q")
        warned = [c for c in screen.notify.call_args_list if c.kwargs.get("severity") == "warning"]
        assert [c.args[0] for c in warned] == [notice]
