"""Command palette provider for lilbee TUI."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from textual.command import CommandInput, Hit, Hits, Provider
from textual.widgets import Input

from lilbee.app.services import get_services
from lilbee.catalog import display_label_for_ref
from lilbee.cli.tui import messages as msg
from lilbee.cli.tui.command_registry import COMMANDS, SlashCommand, get_command
from lilbee.cli.tui.thread_safe import call_from_thread
from lilbee.runtime.lock import LockTimeoutError

if TYPE_CHECKING:
    from textual.screen import Screen
    from textual.style import Style

    from lilbee.cli.tui.app import LilbeeApp


class LilbeeCommandProvider(Provider):
    """Provides searchable commands for the Textual command palette (Ctrl+P)."""

    def __init__(self, screen: Screen[Any], match_style: Style | None = None) -> None:
        super().__init__(screen, match_style)
        self._models: list[tuple[str, str, Any]] = []
        self._model_lookup: asyncio.Task[list[tuple[str, str, Any]]] | None = None

    @property
    def _app(self) -> LilbeeApp:
        return cast("LilbeeApp", self.screen.app)

    async def startup(self) -> None:
        """Start the model lookup on a thread, once per palette open.

        The lookup asks each local server over HTTP, which can take seconds.
        No search waits for it: the static commands match at once, and the
        model rows join when the lookup lands.
        """
        palette = self.app.screen
        self._model_lookup = asyncio.create_task(asyncio.to_thread(self._model_commands))
        self._model_lookup.add_done_callback(lambda done: self._models_landed(palette, done))

    def _models_landed(
        self, palette: Screen[Any], lookup: asyncio.Future[list[tuple[str, str, Any]]]
    ) -> None:
        """Keep the model rows and search again, unless the palette has closed.

        The search runs again only when a model row matches what the user typed,
        because a fresh search moves the highlight back to the first row.
        """
        if lookup.cancelled():
            return
        error = lookup.exception()
        if error is not None:
            self._app.notify(msg.MODEL_REGISTRY_UNREADABLE.format(error=error), severity="error")
            return
        self._models = lookup.result()
        if self.app.screen is not palette:
            return
        # An app that exits removes the palette's input while the palette is still on top.
        for command_input in palette.query(CommandInput):
            query = command_input.value.strip()
            matcher = self.matcher(query)
            if any(not query or matcher.match(text) > 0 for text, _, _ in self._models):
                palette.post_message(Input.Changed(command_input, command_input.value))

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for cmd_text, help_text, action in self._all_commands():
            score = matcher.match(cmd_text)
            if score > 0:
                yield Hit(score, matcher.highlight(cmd_text), action, help=help_text)

    async def discover(self) -> Hits:
        for cmd_text, help_text, action in self._all_commands():
            yield Hit(1.0, cmd_text, action, help=help_text)

    def _all_commands(self) -> list[tuple[str, str, Any]]:
        return [*self._get_commands(), *self._models]

    def _get_commands(self) -> list[tuple[str, str, Any]]:
        app = self._app
        commands: list[tuple[str, str, Any]] = [
            ("Open chat", "Ask questions about your knowledge base", app.action_open_chat),
            ("Open catalog", "Browse and install models", app.action_open_catalog),
            ("Open status", "Knowledge base status", lambda: app.switch_view("Status")),
            ("Open settings", "View and change settings", lambda: app.switch_view("Settings")),
            ("Choose profile", "Pick the settings profile for this project", app.open_profile_tab),
            ("Analyze documents", "Recommend a profile for your documents", app.start_analyze),
            (
                "Open task center",
                "Monitor background tasks",
                lambda: app.switch_view(msg.TASKS_VIEW),
            ),
            ("Help", "Show keybinding reference", app.action_push_help),
            ("Cycle theme", "Switch to next color theme", app.action_cycle_theme),
            ("Sync documents", "Sync knowledge base", self._action_sync),
            (
                "Retry skipped documents",
                "Re-attempt files that failed a previous sync",
                self._action_retry_skipped,
            ),
            (
                "Delete document",
                "Remove a file from the index (Tab completes names)",
                self._action_delete_document,
            ),
            (
                "Prune ignored documents",
                "Drop indexed documents a .lilbeeignore now excludes",
                self._action_prune_ignored,
            ),
            ("Open wiki", "Browse and generate wiki pages", self._action_open_wiki),
            (
                "Wikify",
                "Generate wiki pages from indexed documents (GPU-heavy)",
                self._action_wikify,
            ),
            (
                "Delete wiki",
                "Remove every generated wiki page and its indexed rows",
                self._action_wipe_wiki,
            ),
            ("Show version", "Display lilbee version", self._action_version),
            (
                "Reset knowledge base",
                "Delete all data (asks for confirmation)",
                self._action_reset,
            ),
            ("Quit", "Exit lilbee", app.action_quit),
        ]

        commands.extend(self._slash_commands())
        return commands

    def _slash_commands(self) -> list[tuple[str, str, Any]]:
        """One palette entry per slash command, mirroring the chat surface."""
        return [
            (cmd.name, cmd.help_text, lambda c=cmd: self._run_slash_command(c)) for cmd in COMMANDS
        ]

    def _run_slash_command(self, cmd: SlashCommand) -> None:
        """Run *cmd* through Chat: dispatch it, or prefill it when it needs arguments."""
        app = self._app
        chat = app.chat_screen()
        if chat is None:
            app.notify(f"Open Chat to run {cmd.name}")
            return
        if "<" in cmd.args_hint:
            # Needs an argument: land in the chat prompt for Tab completion.
            app.switch_view(msg.DEFAULT_VIEW)
            chat.insert_slash_command(cmd.name)
        else:
            # Complete as-is: dispatch like a submitted prompt. Handlers that
            # navigate call switch_view themselves, and switch_view no-ops
            # while another switch is in flight, so don't pre-switch to Chat.
            chat.run_command(cmd.name)

    def _model_commands(self) -> list[tuple[str, str, Any]]:
        """Generate commands for installed models.

        Raises ``OSError`` when the model registry cannot be read.
        """
        from lilbee.modelhub.models import list_installed_models

        return [
            (
                f"Set chat model → {name}",
                "Switch chat model",
                lambda n=name: self._set_model("chat_model", n),
            )
            for name in list_installed_models()
        ]

    def _set_model(self, attr: str, value: str) -> None:
        # Route through LilbeeApp.set_active_model so model-bar / scope chip
        # / status bar subscribers (settings_changed_signal) refresh.
        # circular: commands -> model_pick -> app -> commands
        from lilbee.cli.tui.widgets.model_pick import offer_missing_engine

        app = self._app
        if offer_missing_engine(app, attr, value, partial(self._set_model, attr, value)):
            return
        if app.set_active_model(attr, value) is None:
            return
        display = display_label_for_ref(value) or "off"
        app.notify(f"{attr}: {display}")
        if attr == "chat_model":
            app.title = msg.app_title(value)

    def _action_delete_document(self) -> None:
        """Jump to Chat with /delete prefilled; Tab there completes file names."""
        self._run_slash_command(get_command("/delete"))

    def _action_sync(self) -> None:
        self._app.action_run_sync()

    def _action_retry_skipped(self) -> None:
        """Start a sync that retries failed and partly read files, like ``sync --retry-skipped``."""
        self._app.run_worker(self._retry_skipped, thread=True, exit_on_error=False)

    def _retry_skipped(self) -> None:
        """Release the failed files off the UI thread, since the index write lock can wait."""
        app = self._app
        try:
            cleared = get_services().store.release_failed()
        except LockTimeoutError as exc:
            call_from_thread(app, app.notify, str(exc), severity="error")
            return
        call_from_thread(app, app.notify, msg.retry_skipped_message(len(cleared)))
        call_from_thread(app, app.action_run_sync, True)

    def _action_prune_ignored(self) -> None:
        """Sync with pruning on, the TUI equivalent of ``lilbee sync --prune-ignored``."""
        self._run_slash_command(get_command("/prune-ignored"))

    def _action_version(self) -> None:
        from lilbee.app.version import get_version

        self.screen.app.notify(f"lilbee {get_version()}")

    def _action_open_wiki(self) -> None:
        self._app.switch_view("Wiki")

    def _action_wikify(self) -> None:
        from lilbee.cli.tui.screens.wiki import start_wikify

        start_wikify(self._app)

    def _action_wipe_wiki(self) -> None:
        """Delete the generated wiki.

        The palette is the only TUI route to this while the wiki is off, since
        the wiki view (and its ``W`` binding) is dropped from the nav in that
        state, which is exactly when the leftover pages need removing.
        """
        from lilbee.cli.tui.screens.wiki import confirm_wiki_wipe

        confirm_wiki_wipe(self._app)

    def _action_reset(self) -> None:
        """Trigger /reset from the palette so the ConfirmDialog flow fires."""
        self._run_slash_command(get_command("/reset"))
