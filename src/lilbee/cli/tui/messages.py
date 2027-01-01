"""Centralized user-facing messages for the TUI.

ALL user-facing text MUST be defined here. Inline strings in
screens and widgets are forbidden -- this enables future i18n
and ensures consistent messaging.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

from lilbee.app.profiles import ProfileEffect, ProfileStatus, RebuildReason
from lilbee.cli.tui.task_queue import TaskReport
from lilbee.core.client_text import full_text
from lilbee.core.config import cfg
from lilbee.core.profile_files import NameProblem, ProfileFolder
from lilbee.core.remedy import Step, Worded, engine_command, remedy
from lilbee.data.store import LOCAL_OWNER, agent_name
from lilbee.data.types import (
    PARTLY_READ_FILE_COLUMN,
    PARTLY_READ_PAGES_COLUMN,
    PARTLY_READ_TITLE,
    SyncResult,
    failed_page_message,
)
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.gpu_backends import IntelHintKind, IntelUtilHint
from lilbee.providers.roles import EngineBackend
from lilbee.runtime.progress import OcrBackendUsed
from lilbee.wiki.shared import WIKI_TYPE_HEADINGS as _WIKI_TYPE_HEADINGS

log = logging.getLogger(__name__)


def app_title(model: str) -> str:
    """The window title showing the active chat model. Single source so every
    code path that sets the title uses the same format."""
    return f"lilbee: {model}" if model else "lilbee"


# The app's words for each step a shared message names (see core.remedy).
APP_REMEDIES: dict[Step, str] = {
    Step.ADD_DOCUMENTS: (
        "Add a folder with `/add <folder>`, then ask again. "
        "Press F3 to switch to Chat mode and ask without documents."
    ),
    Step.ANALYZE: "/analyze",
    Step.ANALYZE_OFF: "/analyze off",
    Step.CHOOSE_MODEL: "pick one with /models",
    Step.CLEAR_PLACEMENT: "press ctrl+x in the fleet panel (ctrl+g) or set a new one",
    Step.DOWNLOAD_AGAIN: "Run /remove {model}, then download it again from /models.",
    Step.DOWNLOAD_IT: "Download it from /models.",
    Step.DOWNLOAD_WEIGHTS: "find {ref} in /models",
    Step.ENGINE: "/engine {command}",
    Step.INSTALL_FIRST_MODEL: "Pick one in the Catalog tab.",
    Step.INSTALL_FROM_CATALOG: "Install it from /models",
    Step.DOWNLOAD_GGUF: "/models",
    Step.LOGIN: "Run /login, or set the HF_TOKEN variable and restart lilbee.",
    Step.PICK_EMBEDDING_MODEL: "press Esc, then m, then 3 to pick one.",
    Step.PICK_MODEL: "Pick one with /models.",
    Step.REBUILD: "/rebuild",
    Step.REMOVE_AND_DOWNLOAD: (
        "Remove that model with /remove, then download it again from /models."
    ),
    Step.REMOVE_MODEL: "/remove {model}",
    Step.SETUP_CRAWLER: "lilbee downloads it when you run /crawl.",
    Step.STATUS: "/status",
    Step.STOP_ENGINE: "Move its models to another engine with /engine use, then ",
    Step.SYNC: "/sync",
    Step.USE_ROLE_MODEL: "/models",
    Step.WIKI_BUILD: "Wikify (b on the Wiki view)",
}


def in_app(text: str) -> str:
    """The full side of *text* with the app's words for each remedy."""
    shown = full_text(text)
    # A text with no remedy is a plain string.
    return shown.wording(APP_REMEDIES) if isinstance(shown, Worded) else shown


def _worded_value(value: object) -> object:
    """*value* in the app's words when it is a message or an error that carries one."""
    # The value is any argument of ``format``; ``str`` of a text gives the client's side.
    if isinstance(value, BaseException):
        return in_app(str(value))
    return in_app(value) if isinstance(value, str) else value


class Template(str):
    """A message of the app that shows another message or an error inside it."""

    def format(self, *args: object, **kwargs: object) -> str:
        return super().format(
            *(_worded_value(value) for value in args),
            **{name: _worded_value(value) for name, value in kwargs.items()},
        )


CMD_UNKNOWN = "Unknown command: {cmd}"
CMD_ADD_NOT_FOUND = "Not found: {path}"
CMD_ADD_SUCCESS = "Added {count} file(s), syncing..."
CMD_ADD_RELOCATED = "{count} already indexed, location changed: relinked (no re-embed)."
CMD_ADD_DUPLICATE_TITLE = "File already in knowledge base"
CMD_ADD_DUPLICATE_MESSAGE = "{name} is already in the knowledge base. Overwrite and re-sync?"
CMD_ADD_SKIPPED_DUPLICATE = "Kept existing copy of {name}."
CMD_ADD_NAME_TAKEN = "The name {name} is taken by another source (use --force to overwrite)."
CMD_ADD_TRACKED = "Already tracked: {names}. Syncing."
CMD_ADD_OVERLAPPING = "Overlaps a registered source: {names}. Syncing."
CMD_ADD_CONTAINING = "Not added, it contains a source lilbee already indexes: {names}."
CMD_ADD_ABSORBED = "{parent} now includes the source {children}."
CMD_ADD_NOTHING = "Nothing to add: no path reached the knowledge base."
CMD_ADD_USAGE = "Usage: /add [--ocr MODE] [--ocr-timeout SECONDS] <path>"
CMD_OCR_UNKNOWN_OPTION = "Unknown option {flag}"
CMD_OCR_NEEDS_VALUE = "{flag} needs a value"
CMD_OCR_ON_URL = "--ocr and --ocr-timeout do not apply to a URL"
CMD_SYNC_UNKNOWN_ARGUMENT = "Unknown argument {rest}"
CMD_CRAWL_FLAG_NOT_A_NUMBER = "{flag} must be a whole number"
CMD_CRAWL_STARTED = "Crawling {url}..."
CMD_CRAWL_PAGE = "Crawling [{current}/{total}]: {url}"
CMD_CRAWL_PAGE_INDETERMINATE = "Crawling... ({current} pages so far): {url}"
MODEL_REASON_DEFAULT = "it could not be resolved"
MODEL_FALLBACK_NOTICE = Template(
    "{label} model '{original}' is unavailable ({reason}); using '{effective}' for this session. "
    "Pick a different model or restore the original to clear this notice."
)
MODEL_FALLBACK_FAILED = Template(
    "{label} model '{original}' is unavailable ({reason}) and the fallback '{effective}' was "
    "rejected; keeping '{original}'. Pick a working {label} model in settings."
)
MODEL_ENV_PIN_UNUSABLE = Template(
    "{label} model '{original}' is unavailable ({reason}). {env_var} sets it, so lilbee keeps "
    "it. Unset {env_var} or point it at an installed model."
)
MODEL_CLI_PIN_UNUSABLE = Template(
    "{label} model '{original}' is unavailable ({reason}). The --model flag sets it, so lilbee "
    "keeps it. Pass a different model to --model or drop the flag."
)
MODEL_UNUSABLE_NO_FALLBACK = Template(
    "{label} model '{original}' is unavailable ({reason}) and nothing is installed to fall back "
    "to. Pick one from the catalog."
)
MODEL_REGISTRY_UNREADABLE = Template("Could not read the installed models: {error}")
MODEL_ADOPTED_LOG = "{label} model: using installed '{effective}'."
ENGINE_PICK_NOT_SAVED = "The model was not chosen. Pick it again to retry."
ENGINE_PICK_NOT_DOWNLOADED = "The model was not downloaded."
FIRST_START_CHOSE = "Using {choices}. Change it in Settings."
FIRST_START_CHOICE = "{name} for {label}"
FIRST_START_SEPARATOR = " and "
CMD_CRAWL_SUCCESS = "Crawled {count} page(s) from {url}"
CMD_CRAWL_PAGES_FAILED = Template("{count} page(s) failed; last: {reason}")
SETUP_CHROMIUM_NAME = "Install Chromium browser"
SETUP_BROWSER_WARM_UP = "Start the browser"
SETUP_CHROMIUM_DETAIL = "chromium: {done}/{total} MB"
SETUP_CHROMIUM_DETAIL_UNKNOWN = "chromium: {done} MB"
SETUP_CHROMIUM_CLI_PROGRESS = "  chromium: {pct}%"
SYNC_FAILED_FILES = "Sync failed for {files}"
SYNC_FAILED_TOAST = (
    "Sync failed for {count} file(s). Press Esc to leave the prompt. "
    "Then press t to see the reason. Fix it, then press S to sync again."
)
SYNC_SKIPPED_NO_VISION = (
    "Skipped (no text extracted): {files}. "
    "Configure a vision_model in Settings to OCR scanned PDFs."
)
SYNC_SKIPPED_OCR_OFF = (
    "Skipped (no text extracted, OCR is off): {files}. "
    "Set ocr to auto in Settings to read scanned pages."
)
# Picker labels for settings whose raw values read poorly, keyed by setting then value.
SETTING_CHOICE_LABELS: dict[str, dict[str, str]] = {
    "ocr": {"auto": "Read", "all": "Read every page", "off": "Skip"},
    "flash_attention": {"True": "On", "False": "Off"},
}
# The blank row of a Select for a setting that can also be unset.
SETTING_AUTO_LABEL = "Auto"
SYNC_SKIPPED_VISION_FAILED = (
    "Skipped (vision OCR returned no text): {files}. See {log_path} for the underlying error."
)
SYNC_HELD_OUT = (
    '{count} file(s) stay held out of the index. Run "Retry skipped documents" to index them again.'
)
SYNC_UNREADABLE_FOLDER = "Could not open folder: {folder}"
STATUS_HELD_OUT_TITLE = "Held out of the index"
STATUS_HELD_OUT_EMPTY = "No files are held out."
STATUS_HELD_OUT_MORE = "{count} more held out"
STATUS_PARTLY_READ_TITLE = PARTLY_READ_TITLE
STATUS_PARTLY_READ_SHOWN = "{shown} of {total} partly read files shown"
STATUS_PARTLY_READ_EMPTY = "Every indexed file was read in full."
STATUS_PARTLY_READ_FILE = PARTLY_READ_FILE_COLUMN
STATUS_PARTLY_READ_PAGES = PARTLY_READ_PAGES_COLUMN
SYNC_PARTLY_READ = "OCR failed on pages of {count} file(s). Open Tasks and press i for the details."
TASK_REPORT_PARTIAL = "{count} partly read"
TASK_REPORT_FAILED = "{count} failed"
TASK_REPORT_SKIPPED = "{count} skipped"
TASK_REPORT_HINT = "i for details"
TASK_DETAIL_HINT = "Esc / i / q to close"
TASK_DETAIL_CLOSE = "Close"
TASK_DETAIL_NONE = "This task has no file details."
TASK_DETAIL_FAILED_TITLE = "Failed"
TASK_DETAIL_SKIPPED_TITLE = "Skipped"
TASK_DETAIL_NO_REASON = "no reason recorded"


def task_report_summary(report: TaskReport) -> str:
    """The Task Center detail line counting what an ingest task did not fully index."""
    counts = {
        TASK_REPORT_PARTIAL: len(report.partial),
        TASK_REPORT_FAILED: len(report.failed),
        TASK_REPORT_SKIPPED: len(report.skipped),
    }
    parts = [label.format(count=count) for label, count in counts.items() if count]
    return "  ·  ".join([*parts, TASK_REPORT_HINT])


def _reason_section(title: str, reasons: dict[str, str]) -> list[str]:
    """One detail section listing each file with its reason; empty when *reasons* is."""
    if not reasons:
        return []
    lines = [title]
    lines += [
        f"  {name}: {in_app(reason) or TASK_DETAIL_NO_REASON}" for name, reason in reasons.items()
    ]
    return [*lines, ""]


def task_report_text(report: TaskReport) -> str:
    """The detail view body: partly read files with failed pages, then failed and skipped files."""
    lines: list[str] = []
    if report.partial:
        lines.append(PARTLY_READ_TITLE)
        for partial in report.partial:
            lines.append(f"  {partial.name}")
            lines += [
                f"    {failed_page_message(page, name=partial.name)}" for page in partial.pages
            ]
        lines.append("")
    lines += _reason_section(TASK_DETAIL_FAILED_TITLE, report.failed)
    lines += _reason_section(TASK_DETAIL_SKIPPED_TITLE, report.skipped)
    return "\n".join(lines).rstrip()


CMD_RETRY_SKIPPED_NONE = "No failed files to retry; reading partly read files again."
CMD_RETRY_SKIPPED_SOME = (
    "Retrying {count} failed file(s) and reading partly read files again; "
    "removed sources stay removed."
)
CMD_PRUNE_IGNORED_NONE = "Nothing indexed matches your ignore patterns."
CMD_PRUNE_IGNORED_SOME = "Dropped {count} document(s) your ignore patterns exclude."


def sync_skipped_message(result: SyncResult, log_path: Path) -> str:
    """The skipped-files message for the OCR the skipped files' extraction ran with.

    OCR off names the setting; vision OCR that returned nothing points at
    *log_path* (the running process's own log file); otherwise (Tesseract, or
    no OCR involved) the advice is a vision model.
    """
    files = ", ".join(result.skipped)
    backends = {report.backend for report in result.skipped_ocr.values()}
    if OcrBackendUsed.NONE in backends:
        return SYNC_SKIPPED_OCR_OFF.format(files=files)
    if OcrBackendUsed.VISION in backends:
        return SYNC_SKIPPED_VISION_FAILED.format(files=files, log_path=log_path)
    return SYNC_SKIPPED_NO_VISION.format(files=files)


def retry_skipped_message(count: int) -> str:
    """Toast for the 'Retry skipped documents' command."""
    return CMD_RETRY_SKIPPED_NONE if count == 0 else CMD_RETRY_SKIPPED_SOME.format(count=count)


def prune_ignored_message(count: int) -> str:
    """Toast for the '/prune-ignored' command."""
    return CMD_PRUNE_IGNORED_NONE if count == 0 else CMD_PRUNE_IGNORED_SOME.format(count=count)


CMD_DELETE_NO_DOCS = "No documents indexed"
CMD_DELETE_READ_FAILED = "Could not read the document list"
CMD_DELETE_USAGE = "Documents: {names}\nUsage: /delete <filename>"
CMD_DELETE_USAGE_MORE = ", and {count} more"
CMD_DELETE_NOT_FOUND = "Not found: {name}"
CMD_DELETE_SUGGESTION = "Did you mean {name}?"
CMD_DELETE_SUCCESS = "Deleted {name}"
CMD_REMEMBER_USAGE = "Usage: /remember <text>  (prefix with 'pref:' for a preference)"
CMD_REMEMBER_SUCCESS = "Remembered ({kind})."
CMD_REMEMBER_NO_EMBED = "No embedding model. Press m and install one to save memories."
MEMORY_AUTO_EXTRACTED = "Noted {count} memory(s) to review in /memories"
CMD_EXPORT_USAGE = "Usage: /export <path.parquet|path.jsonl>"
CMD_EXPORT_SUCCESS = "Exported {pages} page(s) to {output}"
CMD_IMPORT_USAGE = "Usage: /import <path.parquet|path.jsonl>"
CMD_IMPORT_SUCCESS = "Imported {sources} source(s) ({pages} pages, {chunks} chunks)"
CMD_RESET_SUCCESS = "Knowledge base reset"
CMD_RESET_PARTIAL = "Knowledge base reset ({skipped} item(s) could not be deleted)"
CMD_RESET_FAILED = Template("Reset failed: {error}")
CMD_RESET_CONFIRM_TITLE = "Reset the knowledge base?"
CMD_RESET_CONFIRM_MESSAGE = "This permanently deletes all indexed data."
CMD_REBUILD_CONFIRM_TITLE = "Rebuild the index?"
CMD_REBUILD_CONFIRM_MESSAGE = (
    "Drops every chunk and re-embeds the documents directory from "
    "scratch. Takes minutes on large libraries. Source files on disk "
    "are left alone."
)
TASK_NAME_SYNC = "Sync documents"
TASK_NAME_WIKI = "Wikify"
TASK_NAME_WIKI_WIPE = "Delete wiki"
TASK_NAME_REBUILD = "Rebuild index"
TASK_NAME_IMPORT = "Import {file}"
TASK_NAME_EXPORT = "Export {file}"
TASK_NAME_ANALYZE = "Analyze {folder}"
IMPORT_STATUS_LOADING = "Loading dataset..."
EXPORT_STATUS_RUNNING = "Exporting..."
CMD_SET_UNKNOWN = "Unknown setting: {key}"
CMD_SET_SUCCESS = "{key} = {value}"
CMD_SET_AUTO = "auto"
CMD_SET_EMPTY_LIST = "(empty list)"
# Stands in for a credential's value wherever one would otherwise be echoed.
MASKED_VALUE = "************"
CMD_SET_INVALID = Template("Invalid value for {key}: {error}")
CMD_SET_TYPE_HINT = "{key} needs {kind}"
CMD_SET_CHOICES = "{key} must be one of {choices}"
CMD_SET_READONLY = "{key} is read-only; use the Models screen"
CMD_MODEL_SET = "Model set to {name}"
# Shown while a model swap's fleet reload runs off the event loop, so the swap
# reads as in-progress instead of a frozen TUI. Role-neutral: shared by the chat
# swap and the embed/vision/rerank swaps in model_pick, which name the model in
# their own surfaces (the chat input placeholder and warm footer for chat).
MODEL_SWAP_APPLYING = "Switching model, loading…"
MODEL_SWAP_QUEUED = "Switching to {name} when this answer finishes"
MODEL_SWAP_DONE = "Now using {name}"
MODEL_SWAP_FAILED = Template("Could not switch model: {error}")
MODEL_SWAP_REPLACED = Template(
    "Could not switch model: {error}. {name} was chosen meanwhile and stays in use."
)
MODEL_SWAP_STUCK = Template(
    "Could not switch model: {error}. The old model could not be restored, so {name} is in use."
)
# Chat-input placeholder while a swap holds the input disabled: names the target
# model and says the input is waiting on it, so the disabled box is never a
# silent dead end. The warm progress itself shows in the task-bar footer.
CHAT_INPUT_SWITCHING = "Switching to {name} · chat unlocks when the model is ready…"
# Chat-input placeholder while a placement change reloads the whole fleet.
CHAT_INPUT_RELOADING = "Reloading the engine · one moment…"
# Chat-input placeholder while the first engine load of the session runs.
CHAT_INPUT_ENGINE_LOADING = "Loading the model · commands work, prompts wait…"
# Chat-input placeholder after the first engine load failed; a prompt restarts it.
CHAT_INPUT_ENGINE_FAILED = "Model failed to load · send a prompt to retry"
# Shown when a prompt is sent while the first engine load is still running.
CHAT_ENGINE_LOADING = "The model is still loading. Press Enter again when it is ready."
# Shown when the user tries to send a prompt while the new chat model is still loading.
CHAT_MODEL_SWITCHING = "Still switching model. One moment, then send your prompt."
FLEET_RELOADING = "Applying placement, reloading the fleet. One moment, then send your prompt."
# Startup gate: shown from the moment the TUI paints until the app can serve.
STARTUP_PREPARING = "Preparing lilbee"
STARTUP_FAILED = Template("lilbee could not start: {error}")
CHAT_STACK_FAILED = Template("lilbee could not load its chat screen: {error}")
# Engine-load status painted into the pending answer while a prompt waits on a
# cold engine, and the failure that wait can end in.
ENGINE_READING_WEIGHTS = "Reading {name} weights"
ENGINE_WARMING = "Warming up the model"
# Names the phase, like its siblings above; "almost ready" promised a finish
# time the engine had not committed to (same rename as TASKBAR_WARM_LOADING).
ENGINE_ALMOST_READY = "Loading the engine"
ENGINE_LOAD_FAILED = Template("The engine failed to load: {error}")
ENGINE_FAILED_HINT = "Open the Catalog to install a model, or pick a different one in Settings."
ENGINE_SMALLER_MODEL_HINT = "Pick a smaller model in the Catalog or in Settings."
ENGINE_NOT_READY = "The engine is not ready yet. Send your prompt again in a moment."
# Shown once when a prompt first waits on a cold engine and keep_engine_warm is off.
ENGINE_WARM_TIP = "Tip: Settings > Keep engine warm makes the next launch fast"
# Status painted into the pending answer when retrieval ran on a rewritten follow-up.
SEARCHING_FOR = "Searching for: {query}"
CMD_REMOVE_USAGE = "Usage: /remove <model_name>"
CMD_REMOVE_NOT_FOUND = "{name} is not installed"
CMD_REMOVE_SUCCESS = "Removed {name}"
CMD_REMOVE_FAILED = Template("Failed to remove {name}: {error}")
CMD_REMOVE_KEPT_FILES = (
    "Kept each file that lilbee has no download record for, or that changed since the download. "
    "Delete a file below if no other program uses it:\n{paths}"
)
PRESET_USAGE = (
    "Use /preset list, /preset add NAME URL --roles ROLES, /preset edit NAME, "
    "or /preset remove NAME."
)
PRESET_KEY_IN_DIALOG = "Give the API key in the preset dialog. Run /preset edit NAME."
PRESET_LIST_EMPTY = "No server presets."
PRESET_ADDED = "Added server preset {name!r}."
PRESET_UPDATED = "Updated server preset {name!r}."
PRESET_REMOVED = "Removed server preset {name!r}."
PRESET_REMOVE_CONFIRM_TITLE = "Remove server preset?"
PRESET_REMOVE_CONFIRM_MESSAGE = "Remove the server preset {name!r}? Its stored key goes with it."
PRESET_KEY_SET = "set"
PRESET_KEY_NONE = "none"
PRESET_NO_VALUE = "-"
PRESET_INVALID_URL = "(invalid)"
SETTINGS_PRESETS_TAB = "Presets"
SETTINGS_PRESETS_EMPTY = "No server presets."
SETTINGS_PRESETS_ADD = "Add preset"
SETTINGS_PRESETS_EDIT = "Edit"
SETTINGS_PRESETS_REMOVE = "Remove"
PRESET_RESERVE_GIB = "{gib:g} GiB"
SETTINGS_PRESETS_ROW = (
    "{name}   {url}   roles: {roles}   wire: {wire}   reserve: {reserve}   key: {key}"
)
PRESET_DIALOG_ADD_TITLE = "Add server preset"
PRESET_DIALOG_EDIT_TITLE = "Edit server preset {name!r}"
PRESET_DIALOG_NAME_LABEL = "Name"
PRESET_DIALOG_URL_LABEL = "URL"
PRESET_DIALOG_URL_PLACEHOLDER = "http://127.0.0.1:8000/v1"
PRESET_DIALOG_ROLES_LABEL = "Roles"
PRESET_DIALOG_WIRE_LABEL = "Rerank wire"
PRESET_DIALOG_RESERVE_LABEL = "Memory reserve (GiB)"
PRESET_DIALOG_RESERVE_PLACEHOLDER = "Optional, for a server on this computer"
PRESET_DIALOG_KEY_LABEL = "API key"
PRESET_DIALOG_KEY_ADD_PLACEHOLDER = "Optional"
PRESET_DIALOG_KEY_EDIT_PLACEHOLDER = "Blank keeps the stored key"
PRESET_DIALOG_KEY_STATE = "Key: {state}"
PRESET_DIALOG_SAVE = "Save"
PRESET_DIALOG_CANCEL = "Cancel"
PRESET_DIALOG_CLEAR_KEY = "Clear key"
CMD_CANCEL = "Cancelled active operations"
CMD_CLEAR = "Conversation cleared"
SESSIONS_DISABLED_TITLE = "Sessions are turned off"
SESSIONS_DISABLED_MESSAGE = (
    "Conversations are not being saved. Turn sessions on in Settings to list, "
    "resume, and manage past chats."
)
SESSIONS_COUNT = "{count} saved"
SESSIONS_EMPTY = "No saved conversations yet."
SESSIONS_FILTER_PLACEHOLDER = "Filter conversations…"
SESSIONS_RENAME_PLACEHOLDER = "New name…  enter saves, esc cancels"
SESSIONS_ROW_META = "{count} msgs · {model}"
SESSIONS_RESUMED = "Resumed · {title}"
SESSIONS_MODEL_UNAVAILABLE = (
    "This conversation used {model}, which isn't installed. Keeping {current}."
)
SESSIONS_NEW = "Started a new chat"
SESSIONS_DELETED = "Deleted · {title}"
SESSIONS_GONE = "This conversation was deleted, so it cannot be resumed."
SESSIONS_RENAME_GONE = "This conversation was deleted, so it cannot be renamed."
SESSIONS_DELETE_CONFIRM_TITLE = "Delete session"
SESSIONS_DELETE_CONFIRM = "Delete “{title}”? This cannot be undone."
SESSIONS_HINT = "↵ resume   ^n new   ^r rename   ^d delete   esc close"
SESSIONS_SAVE_FAILED = Template("Could not save the answer to this session: {error}")
FORK_PICKER_TITLE = "Fork after an answer"
FORK_PICKER_ANSWER_TO = "Answer to: {question}"
FORK_PICKER_HINT = "↑↓ select   Enter fork   Esc close"
FORK_DONE = "Forked · {title}"
FORK_FAILED = Template("Could not fork: {error}")
FORK_NO_SESSION = "Nothing to fork yet. Send a message first."
FORK_NO_ANSWER = "Nothing to fork yet. You can fork after the first answer."
FORK_SESSION_GONE = "This conversation was deleted, so it cannot be forked."
EXPORT_CHAT_DONE = "Exported to {path}"
EXPORT_CHAT_FAILED = Template("Could not export: {error}")
EXPORT_CHAT_NO_SESSION = "Nothing to export yet. Send a message first."
EXPORT_CHAT_SESSION_GONE = "This conversation was deleted, so it cannot be exported."
# The context chip: how much of this chat the model can still see.
#
# "context", not "memory": lilbee already has a Memory feature (/memories, the
# Memory settings group), so "memory 85%" reads as though those were 85% full.
# The jargon was never the problem; the collision was.
CONTEXT_CHIP_USAGE = "context {percent}%"
# Only when compaction is off and the window is nearly full: say what is about to
# happen, not what to do. The user can still act (turn compaction on, or ask the
# thing they care about now), which is what makes it worth saying at all. With
# compaction on there is nothing to decide, so the plain percentage stands.
CONTEXT_CHIP_USAGE_DROPPING = "context {percent}% · dropping soon"
CONTEXT_CHIP_COMPACTING = "condensing…"
CONTEXT_CHIP_ESTIMATE = "~{percent}"
CONTEXT_CHIP_TOOLTIP = (
    "How much of this chat still fits in the model's context. Older turns drop out "
    "when it fills; they stay on screen but the model stops seeing them. Turn on "
    "chat_compaction in Settings to condense them into a summary instead."
)

RELEASE_AVAILABLE = "lilbee {version} is out. To upgrade: {command}"
RELEASE_UPGRADE_AUR = "update the AUR package {name}"

# Rules drawn in the log where the model's view of the chat changes. The
# transcript above them stays whole and scrollable, so every one of these is
# about what the model is *sent*, never about deleting anything.
#
# One shape for the family -- "N earlier messages <what happened>" -- so a reader
# learns it once instead of parsing three sentences about one idea. These are
# titles for a rich Rule, which draws the line out to the full width itself: no
# dashes belong in the strings.
CHAT_COMPACTED = "{count} earlier messages condensed to a summary"
CHAT_TRIMMED = "{count} earlier messages dropped from context"
# Turns that fell out with no summary standing in for them: this model's context
# is too small to carry that much conversation, however it is condensed. Say so,
# or the model just looks like it forgot for no reason.
CHAT_COMPACTION_STRANDED = "{count} more dropped · too much for this context"

CHAT_COMPACTED_TOAST = "The context filled up, so earlier turns were condensed to keep them."
CHAT_TRIMMED_TOAST = (
    "The chat outgrew this model's context, so earlier turns dropped out of what it "
    "can see. Turn on chat_compaction in Settings to condense them instead."
)
CHAT_COMPACTED_STRANDED_TOAST = (
    "This model's context is too small for the whole conversation. Recent turns were "
    "condensed; older ones were dropped."
)
CMD_THEME_UNKNOWN = "No theme called {name}. Themes: {names}"
CMD_WIKI_DISABLED = "Wiki is disabled (set wiki = true in settings)"
CMD_WIKI_GENERATE_NO_EVIDENCE = (
    "Nothing left in the index for {slug}; its sources are gone. "
    "Run `lilbee wiki index` to refresh."
)
CMD_WIKI_WIPE_NEEDS_YES = "Use --yes to confirm wiping the wiki in JSON mode"
CMD_WIKI_WIPE_WARNING = (
    "This deletes every generated wiki page and its indexed rows.\n  Pages: {path}"
)
TASK_NAME_CRAWL = "Crawl {url}"
STREAM_ERROR = Template("\n\n*Error: {error}*")
STREAM_DISCONNECTED = "\n\n*The engine connection dropped before the answer finished.*"
STREAM_CANCELLED = "\n\n*Response cancelled.*"
SYNC_STATUS_SYNCING = "Syncing..."
SYNC_STATUS_DONE = "Synced ({count} docs)"
SYNC_FILE_PROGRESS = "Syncing [{current}/{total}]: {file}"
SYNC_TESSERACT_OCR = "Running Tesseract OCR on {file} ({total} pages in the file)"
SYNC_ALREADY_ACTIVE = "Sync in progress, please wait"
SYNC_CANCELLING = "A cancelled {kind} is still stopping, please wait"
TASK_STATUS_CANCELLING = "cancelling"
TASKBAR_CANCELLING = "Cancelling"
REBUILD_OWED = "The rebuild starts when the current work ends"
CONFIRM_YES_LABEL = "Yes (y)"
CONFIRM_NO_LABEL = "No (n)"
CRAWL_DIALOG_TITLE = "Crawl a URL"
CRAWL_DIALOG_URL_PLACEHOLDER = "example.com (https:// added automatically)"
CRAWL_DIALOG_DEPTH_PLACEHOLDER = "blank = no limit"
CRAWL_DIALOG_MAX_PAGES_PLACEHOLDER = "clear for unlimited"
CRAWL_DIALOG_URL_LABEL = "URL"
CRAWL_DIALOG_RECURSIVE_LABEL = "Recursive (crawl whole site)"
CRAWL_DIALOG_BROWSER_LABEL = "Use browser (enables JavaScript, uses more memory)"
CRAWL_DIALOG_DEPTH_LABEL = "Depth cap"
CRAWL_DIALOG_MAX_PAGES_LABEL = "Max pages (clear for unlimited)"
CRAWL_DIALOG_SUBMIT = "Crawl"
CRAWL_DIALOG_CANCEL = "Cancel"
CRAWL_DIALOG_URL_REQUIRED = "URL is required"
CRAWL_DIALOG_INVALID_URL = Template("Invalid URL: {error}")
CRAWL_DIALOG_INVALID_NUMBER = "{field} must be a positive integer or blank"
CRAWL_DIALOG_LOGIN_LABEL = "Login for this crawl (optional, sent to this host only)"
CRAWL_DIALOG_AUTHORIZATION_LABEL = "Authorization header"
CRAWL_DIALOG_USERNAME_LABEL = "Username"
CRAWL_DIALOG_PASSWORD_LABEL = "Password"  # noqa: S105  a field label, not a secret
CRAWL_DIALOG_COOKIE_LABEL = "Cookie"
CRAWL_DIALOG_LOGIN_PLACEHOLDER = "blank = use the stored login, if any"
CRAWL_DIALOG_INVALID_LOGIN = Template("Invalid login: {error}")
THEME_SET = "Theme: {name}"
HEADING_INSTALLED = "Installed"
HEADING_MATCHES = "Matches"
CATALOG_TAB_DISCOVER = "Discover"
CATALOG_TAB_CHAT = "Chat"
CATALOG_TAB_EMBED = "Embed"
CATALOG_TAB_VISION = "Vision"
CATALOG_TAB_RERANK = "Rerank"
CATALOG_TAB_LIBRARY = "Library"
CATALOG_FRONTIER_SUMMARY = "{count} cloud models across {providers} providers"
CATALOG_GRID_LOAD_MORE = "{count} loaded · keep scrolling for more"
CATALOG_GRID_ALL_LOADED = "All {count} models loaded"
CATALOG_GRID_CUT_SHORT = "{count} models loaded · the listing stops here, search to narrow it"
CATALOG_LIST_COUNT = "{count} models"
CATALOG_NPU_HEADING = "NPU models ({engine})"
CATALOG_LISTED_ROW = "{engine}: downloads on first use"
CATALOG_LISTED_CARD = "Downloads on first use"
CATALOG_FORMATS_HEADING = "Formats"
CATALOG_FORMAT_NO_ENGINE = "no engine"
CATALOG_FORMAT_DOWNLOAD = "{size} download"
ENGINES_PLACE = "Settings > Engines"
CATALOG_ENGINES_LINE = (
    f"[@click=screen.open_engines]More engines run more models. Click here for {ENGINES_PLACE}.[/]"
)
CATALOG_HIDDEN_TITLE = "Hidden models"
CATALOG_HIDDEN_LINE = Template("{repo}: {reason}")
CATALOG_HIDDEN_MORE = "and {count} more"
CATALOG_NOTHING_HIDDEN = "No model is hidden here."
CATALOG_NO_MATCH = 'No model matches "{query}". Press / and try a shorter name.'
CATALOG_HUB_UNREACHABLE = "HuggingFace could not be reached. Press ctrl+y to try again."
CATALOG_HUB_REFUSED = "HuggingFace refused the request. Wait, then press ctrl+y to try again."
FORMAT_PICKER_TITLE = "Install {name} as"
FORMAT_PICKER_HINT = "↑↓ select   Enter install   Esc close"
FORMAT_ROW_DEFAULT = "(default)"
FORMAT_ROW_SEPARATOR = "  ·  "
FORMAT_SIZE_UNKNOWN = "size unknown"
FORMAT_FIT_FITS = "fits"
FORMAT_FIT_TIGHT = "tight"
FORMAT_FIT_WONT_RUN = "won't run"
FORMAT_NO_ENGINE = "no engine"
FORMAT_ENGINE_DOWNLOAD = "engine download {size}"
FORMAT_ENGINE_DOWNLOAD_NO_SIZE = "engine download"
CATALOG_LIST_CUT_SHORT = "{count} models · listing cut short, search to narrow it"
CATALOG_LOADING = "{frame} loading…"
CATALOG_LIST_LOADING_MORE = "{count} models · loading more…"
CATALOG_GRID_LOADING_MORE = "{frame} loading more models…"
CATALOG_USING_FRONTIER = "Using {name} via the {provider} API"
CATALOG_NEEDS_KEY = "{provider} needs an API key. Set {key_field} in Settings to enable this model."
CATALOG_KEY_REJECTED = (
    "{provider} rejected the API key. Set a valid {key_field} in Settings to enable this model."
)
KEY_STATUS_READY = "ready"
KEY_STATUS_NEEDS_KEY = "needs key"
KEY_STATUS_KEY_REJECTED = "key rejected"
CATALOG_USING_REMOTE = "Using {name} (remote)"
CATALOG_USING_INSTALLED = "Using {name}"
CATALOG_ALREADY_DOWNLOADING = "{name} is already downloading, press t to watch it"
CATALOG_NOT_CHECKED = "not checked"
CATALOG_NONE_RUNS = "No model here runs on this computer."
CATALOG_NONE_RUNS_YET = "No model checked so far runs on this computer."
CATALOG_UNFIT_TITLE = "Download a model that does not run here?"
CATALOG_UNFIT_BODY = "{name} does not run on this computer. {reason}"
CATALOG_PICK_REFUSED = "{name} is not offered, because the engine cannot load its file."
CATALOG_QUEUED_DOWNLOAD = "Queued download: {name}"
CATALOG_WELCOME = "Pick a model to start chatting. The fit chip shows what runs on this machine."
CHAT_READY_TOAST = "{name} is ready to chat. Press c."
CHAT_START_FAILED = Template("{name} did not start, so chat is not ready. {error}")
CHAT_START_UNKNOWN = "{name} reports neither ready nor an error. Press c to try it."
CATALOG_SELECT_FOR_INFO = "Select a model to view info"
CATALOG_FRONTIER_NO_INFO = "Info modal is for downloadable models only"
MODEL_INFO_HINT = "e to change the engine  ·  Space / b pages  ·  Esc / i / q to close"
MODEL_INFO_DESCRIPTION_HEADING = "Description from Hugging Face"
MODEL_INFO_DESCRIPTION_LOADING = "Loading the description…"
MODEL_INFO_DESCRIPTION_NONE = "This model has no description."
MODEL_INFO_DESCRIPTION_OFFLINE = (
    "HuggingFace could not be reached, so the description is not shown."
)
MODEL_INFO_DESCRIPTION_ACCOUNT = (
    "Only an account with access to this model can read its description. "
    "Set a Hugging Face token in Settings."
)
MODEL_INFO_DESCRIPTION_TOO_SLOW = (
    "HuggingFace took too long to send the description. Open this window again to retry."
)
MODEL_INFO_DESCRIPTION_FAILED = "The description could not be loaded."
MODEL_INFO_DESCRIPTION_CUT = (
    "Only the start of the description is shown. The rest is on HuggingFace."
)
MODEL_INFO_PAGE = "Page {page} of {pages}"
MODEL_INFO_HF_LINK = "View on HuggingFace: {url}"
CATALOG_SELECT_TO_DELETE = "Select a model to delete"
CATALOG_NOT_INSTALLED = "{name} is not installed"
CATALOG_CONFIRM_DELETE = "Delete {name}? Press d again to confirm"
CATALOG_DELETED = "Deleted {name}"
CATALOG_DELETE_FAILED = Template("Delete failed: {error}")
CATALOG_FILTER_PLACEHOLDER = "Filter models..."
CATALOG_VIEW_TOGGLE_LIST = "Press v for card view · s to sort"
CATALOG_VIEW_GRID = "Grid"
CATALOG_VIEW_LIST = "List"
CATALOG_SORT_LIST_ONLY = "Sort is available in list view (press v)"
CATALOG_SEARCHING_HF = "Searching HuggingFace…"
CATALOG_SEARCH_HF_CTA = '→ Search HuggingFace for "{query}"'
CHAT_INPUT_PLACEHOLDER_DEFAULT = "Ask…   /  commands   ?  keys   F2  all commands"
# Replaces Textual's default magnifying-glass emoji, which the system emoji font
# draws in its own colors and at double width. Single cell, and distinct from the
# task list's ▶ so the two never read as the same mark.
COMMAND_PALETTE_ICON = "✦"
# Box-drawing, not block elements: shade blocks are dither patterns that draw as
# sparse dashes and full blocks seam per cell wherever the font is not cell-exact.
# Box-drawing pair: the safe default for terminals whose fonts do not tile
# block elements cell-exact (shade blocks render as sparse dashes there).
PROGRESS_BAR_FILL = "━"
PROGRESS_BAR_TRACK = "─"
# Block pair: the full-weight bars, used where the terminal tiles them.
PROGRESS_BAR_FILL_BLOCK = "█"
PROGRESS_BAR_TRACK_BLOCK = "░"


def progress_bar_glyphs() -> tuple[str, str]:
    """Bar fill/track pair: block elements where the terminal tiles them."""
    from lilbee.cli.tui.color_compat import draws_block_bars

    if draws_block_bars():
        return PROGRESS_BAR_FILL_BLOCK, PROGRESS_BAR_TRACK_BLOCK
    return PROGRESS_BAR_FILL, PROGRESS_BAR_TRACK


SLASH_CATALOG_TITLE = "Slash Commands"
SLASH_CATALOG_FILTER_PLACEHOLDER = "Filter commands..."
SLASH_CATALOG_FOOTER_HINT = "↑↓ select   Enter run   Esc close"
SLASH_CATALOG_NO_MATCH = "No commands match"
HELP_HINT_COMMANDS = "type / for commands"
HELP_HINT_KEYS = "? for keys"
HELP_HINT_SEPARATOR = "  ·  "
SCOPE_PILL_BOTH = "Both"
SCOPE_PILL_WIKI = "Wiki"
SCOPE_PILL_RAW = "Raw"
CHAT_BUSY = "Already answering. Press Ctrl+C to cancel, then submit your next prompt."
CHAT_STOPPING = "Stopping the answer. Submit again in a moment."
CHAT_MODEL_DOWNLOADING = "{name} is still downloading. Wait for it to finish, then submit."
MODEL_BEING_DOWNLOADED = (
    "{name} is still downloading. Wait for it to finish before setting it active."
)
CHAT_WELCOME_TITLE = "lilbee"
CHAT_WELCOME_TAGLINE = "your local AI stack and personal encyclopedia."
CHAT_WELCOME_HINT = "Press / for commands, or just ask."
CHAT_WELCOME_STEPS_HEADING = "Next steps:"
CHAT_STEP_PICK_MODEL = "Pick a model: press Esc, then m"
CHAT_STEP_PICK_EMBEDDING = "Pick an embedding model: press Esc, then m, then 3 (Embed)"
CHAT_STEP_ADD_FOLDER = "Add a folder: type /add <folder>"
CHAT_STEP_ASK = "Ask a question"
CHAT_INPUT_NO_MODEL = "No chat model. Press Esc, then m"
CHAT_SUBMIT_NO_MODEL = "No chat model. Press Esc, then m to pick one, then ask again."
CHAT_LOGIN_PROMPT = "Paste your token with /login <token>"
CHAT_LOGGED_IN = "Logged in to HuggingFace"
CHAT_LOGIN_FAILED = "Login failed. Check the token and try again."
CHAT_LOGIN_UNSENDABLE = "The token holds a character that cannot be sent. Copy it again."
LOGIN_SWITCH_NOTE = (
    "HF_HUB_DISABLE_IMPLICIT_TOKEN is set, so lilbee does not send the stored token. "
    "Set the HF_TOKEN variable or the hf_token setting, or unset "
    "HF_HUB_DISABLE_IMPLICIT_TOKEN."
)
CHAT_VERSION = "lilbee {version}"
CHAT_RENDERING = "Rendering: {label}"
LINK_NOT_OPENED = "Link not opened: the file is outside your document folders"
LINK_NOT_A_DOCUMENT = "Link not opened: the target is not a document lilbee can show"
LINK_RESOURCE_FORK = "Link not opened: the file carries Finder resource data, such as a custom icon"
LINK_OPEN_FAILED = "Link not opened: the file could not be opened. See the log for details"
SETTINGS_INVALID_VALUE = Template("Invalid value: {error}")
SETTINGS_RESET_TO_DEFAULT_TOOLTIP = "Reset to default"
SETTINGS_SOURCE_USER_PILL = "set by you"
SETTINGS_SOURCE_PROFILE_NAMED_PILL = "profile: {name}"
SETTINGS_SOURCE_PROFILE_PILL = "profile"
# The same word `lilbee settings list` prints for a value lilbee works out itself.
SETTINGS_SOURCE_AUTO_PILL = "auto"

EMBED_SWAP_REBUILD_MESSAGE = (
    "This embedding model needs a rebuild of the index. "
    "Switch now and rebuild? If you answer No, nothing changes."
)
MODEL_ASSIGN_REJECTED = Template("Model not set: {error}")

EMBED_ADOPT_CONFIRM_TITLE = "Use this index's embedder?"
EMBED_ADOPT_CONFIRM_MESSAGE = (
    "This index was built with embedding model '{model}'. Use it for this vault? "
    "lilbee will download it if needed and switch to it. No rebuild is required."
)
EMBED_ADOPT_NOTICE = "This index was built with a different embedder ('{model}')."
EMBED_ADOPT_REBUILD_NOTICE = (
    "This index needs a {dim}-dim embedder. Rebuild it (press S to sync, or run "
    "/rebuild) to use your current model."
)
EMBED_ADOPTING = "Switching to embedder '{model}'..."
EMBED_ADOPTED = "Now embedding with '{model}'."
EMBED_ADOPT_FAILED = Template("Could not adopt embedder: {error}")
EMBED_ADOPT_CANCELLED = "Kept the current embedder."

SETTINGS_RESET_ALL_CONFIRM_TITLE = "Reset all settings?"
SETTINGS_RESET_ALL_CONFIRM_MESSAGE = (
    "Your value for every writable setting is removed, so each one falls back to its default. "
    "Readonly fields (like installed models) are not affected."
)
SETTINGS_RESET_ALL_SUCCESS = "All settings reset to defaults"
SETTINGS_LIST_EDITOR_TITLE = "{key}  ({count} lines)"
SETTINGS_LIST_EDITOR_INVALID_REGEX = Template("Invalid regex on line {n}: {error}")
SETTINGS_LIST_EDITOR_RESTORE_DEFAULTS = "Restore defaults"
SETTINGS_ADVANCED_TITLE = "Advanced ({count})"
SETTINGS_ADVANCED_TITLE_PROFILE = "Advanced ({count}, {profile_set} set by profile)"
SETTINGS_LEAVE_FIELD = "Leave field"
WIKI_EMPTY_STATE = "No wiki pages found"
# spaCy installs its NER model as an importable top-level package.
_SPACY_MODEL_PACKAGE = "en_core_web_sm"
WIKI_EMPTY_NEEDS_SPACY_LEAF = "spaCy not installed (see right pane)"
WIKI_EMPTY_NEEDS_SPACY_DETAIL = (
    "## Wiki entity extraction needs spaCy\n\n"
    "Install it then re-ingest documents:\n\n"
    "```sh\n"
    "uv pip install spacy\n"
    "python -m spacy download en_core_web_sm\n"
    "```"
)


def wiki_empty_state_leaf() -> str:
    """Single-line sidebar tree leaf for the empty-wiki state."""
    if not _spacy_available():
        return WIKI_EMPTY_NEEDS_SPACY_LEAF
    return WIKI_EMPTY_STATE


def wiki_empty_state_detail() -> str:
    """Right-pane markdown body for the empty-wiki state."""
    if not _spacy_available():
        return WIKI_EMPTY_NEEDS_SPACY_DETAIL
    return WIKI_NO_CONTENT


@lru_cache(maxsize=1)
def _spacy_available() -> bool:
    """True when spaCy and its NER model are both importable.

    Presence check only: the empty state repaints on every view switch and
    every filter keystroke, so loading the pipeline here would stall the UI
    thread for a second per paint. Cached because the answer cannot change
    within a session.
    """
    return all(find_spec(name) is not None for name in ("spacy", _SPACY_MODEL_PACKAGE))


WIKI_SEARCH_PLACEHOLDER = "Filter pages..."
WIKI_NO_CONTENT = "Select a page to view"
WIKI_NO_MATCHES = "No pages match '{filter}'"
WIKI_LOAD_FAILED_LEAF = "Failed to load pages (see right pane)"
WIKI_LOAD_FAILED = Template("## Failed to load wiki pages\n\n{error}")
WIKI_BUILD_STARTING = "Starting wiki run..."
WIKI_BUILD_DONE = "Wiki build finished: {count} pages"
WIKI_ALREADY_ACTIVE = "Wiki build in progress, please wait"
WIKI_STUBS_HEADING = "Not written yet"
WIKI_STUB_SUFFIX = "(not written)"
WIKI_STUB_DETAIL = (
    "# {title}\n\n"
    "*This page has not been written yet.*\n\n"
    "{label} appears in {sources}. Opening it offers to write the page, which "
    "spends one LLM call and is GPU-heavy.\n\n"
    "If you would rather not be asked about pages like this, turn the wiki off "
    "in settings."
)
WIKI_STUB_CONFIRM_TITLE = "Write this page?"
WIKI_STUB_CONFIRM_MESSAGE = (
    "Writing {label} spends one LLM call and is GPU-heavy. It draws on {sources}.\n\n"
    "You can turn the wiki off in settings if you would rather not be asked."
)
WIKI_STUB_TASK = "Write {label}"
WIKI_STUB_DONE = "Wrote {label}"
WIKI_STUB_FAILED = Template("Could not write {label}: {error}")
WIKI_READ_FAILED = Template("Could not read the wiki: {error}")
WIKI_STUB_STALE = "Nothing left to write {label} from; its sources are gone"
WIKI_WIPE_CONFIRM_TITLE = "Delete the wiki?"
WIKI_WIPE_CONFIRM_MESSAGE = (
    "This deletes every generated page and its indexed rows. "
    "Your documents are not touched. This cannot be undone."
)
WIKI_WIPE_DISABLED_TITLE = "Wiki turned off. Delete what it generated?"
WIKI_WIPE_DISABLED_MESSAGE = (
    "Turning the wiki off stops new pages being written, but the pages already "
    "generated stay on disk and in search. Delete them now?"
)
WIKI_WIPE_RUNNING = "Deleting wiki pages..."
WIKI_WIPE_DONE = "Wiki deleted: {count} pages removed"
WIKI_WIPE_NOTHING = "No wiki pages to delete"
WIKI_INDEX_LABEL = "Index"
WIKI_LOG_LABEL = "Log"
WIKI_DRAFTS_EMPTY = "No drafts pending review"
WIKI_DRAFTS_LOAD_FAILED = Template("Failed to load drafts: {error}")
WIKI_DRAFTS_COLUMN_SLUG = "Slug"
WIKI_DRAFTS_COLUMN_KIND = "Kind"
WIKI_DRAFTS_COLUMN_DRIFT = "Drift"
WIKI_DRAFTS_COLUMN_FAITHFULNESS = "Faithfulness"
WIKI_DRAFTS_COLUMN_PUBLISHED = "Published?"
WIKI_DRAFTS_KIND_DRIFT = "drift"
WIKI_DRAFTS_DIFF_EMPTY = "Select a draft to view its diff"
WIKI_DRAFTS_DIFF_NONE = "(no differences)"
WIKI_DRAFTS_DIFF_FAILED = Template("Failed to load diff: {error}")
WIKI_DRAFTS_ACCEPT_CONFIRM_TITLE = "Accept draft?"
WIKI_DRAFTS_ACCEPT_CONFIRM_MESSAGE = (
    "Overwrite the published page with {slug} and re-index? This cannot be undone."
)
WIKI_DRAFTS_REJECT_CONFIRM_TITLE = "Reject draft?"
WIKI_DRAFTS_REJECT_CONFIRM_MESSAGE = "Delete draft {slug}? The published page will not change."
WIKI_DRAFTS_ACCEPTED = "Accepted {slug}"
WIKI_DRAFTS_REJECTED = "Rejected {slug}"
WIKI_DRAFTS_ACCEPT_FAILED = Template("Accept failed: {error}")
WIKI_DRAFTS_REJECT_FAILED = Template("Reject failed: {error}")
WIKI_DRAFTS_ACCEPT_TASK = "Accept draft {slug}"
WIKI_DRAFTS_REJECT_TASK = "Reject draft {slug}"
WIKI_DRAFTS_MISSING = "missing: {slug}"
WIKI_DRAFTS_NO_MATCHES = "No drafts match '{filter}'"
WIKI_DRAFTS_PUBLISHED_YES = "yes"
WIKI_DRAFTS_PUBLISHED_NO = "no"
WIKI_DRAFTS_SEARCH_PLACEHOLDER = "Filter drafts..."
MEMORIES_EMPTY = "No memories stored. Use /remember to add one."
MEMORIES_DISABLED = "Memory is off. Enable it with /set memory_enabled true."
MEMORIES_LOAD_FAILED = Template("Failed to load memories: {error}")
MEMORIES_COLUMN_KIND = "Kind"
MEMORIES_COLUMN_SHARED = "Shared"
MEMORIES_COLUMN_FROM = "From"
MEMORIES_FROM_YOU = "you"
MEMORIES_FROM_UNNAMED_AGENT = "unnamed agent"
MEMORIES_FROM_AGENT_NAMED = "agent {name}"
MEMORIES_SHARED_BY_AGENT = "An agent shared this memory. Press d to delete it."
MEMORIES_COLUMN_TEXT = "Memory"
MEMORIES_FLAG_YES = "yes"
MEMORIES_FLAG_NO = "no"
MEMORIES_SEARCH_PLACEHOLDER = "Filter memories..."
MEMORIES_EMPTY_STATE = (
    "Memories are notes lilbee keeps about you between chats. Use /remember to save one."
)
MEMORIES_NO_MATCHES = "No memories match this filter."
MEMORIES_DELETE_CONFIRM_TITLE = "Delete memory?"
MEMORIES_DELETE_CONFIRM_MESSAGE = "Delete this memory? This cannot be undone."
MEMORIES_DELETE_AGENT_CONFIRM_MESSAGE = (
    "An agent stored this memory. If you delete it, the agent loses it too. This cannot be undone."
)
MEMORIES_REMOVED_AGENT_NOTE = "An agent stored it, so the agent loses it too."
MEMORIES_DELETED = "Deleted memory"
MEMORIES_DELETE_FAILED = Template("Delete failed: {error}")
MEMORIES_DELETE_NOT_FOUND = "Memory not found; it may already be gone."
MEMORIES_FLAG_NOT_FOUND = "Memory not found; it may already be gone."
MEMORIES_SHARED_ON = "Shared with agents"
MEMORIES_SHARED_OFF = "No longer shared with agents"
MEMORIES_FLAG_FAILED = Template("Update failed: {error}")
# Re-export the shared heading map with string keys so callers can
# look up by raw ``page_type`` string without coercion.
WIKI_TYPE_HEADINGS: dict[str, str] = {
    kind.value: label for kind, label in _WIKI_TYPE_HEADINGS.items()
}
APP_QUIT_AGAIN_HINT = "Answer cancelled. Press Ctrl+C again to quit."
CATALOG_INFO_MARK = "ⓘ"
CATALOG_INFO_HINT = "↵ Enter to install · i info"
CATALOG_INSTALLED_INFO_HINT = "D / ⌫ to delete · i info"
CATALOG_INFO_TOOLTIP = "Model details (i)"

# Architecture compatibility pill labels (catalog row).
# SUPPORTED renders nothing to keep the row visually quiet for the common case.
COMPAT_PILL_UNSUPPORTED = "unsupported"
COMPAT_PILL_UNKNOWN = "untested"

# Architecture compatibility copy for the catalog detail view + confirm modal.
COMPAT_DETAIL_SENTENCE_SUPPORTED = "An engine on this computer supports it."
CATALOG_DETAIL_ENGINE_LABEL = "Engine: "
CATALOG_DETAIL_ENGINE_CHOSEN = " (chosen for this file)"
CATALOG_DETAIL_ENGINE_NOT_INSTALLED = "not installed"
COMPAT_DETAIL_SENTENCE_UNSUPPORTED = (
    "No engine on this computer supports architecture {arch}. Pull may fail at load."
)
COMPAT_DETAIL_SENTENCE_UNKNOWN = (
    "Architecture unknown until download. Pull will probe the header first."
)
COMPAT_MODAL_TITLE = "Architecture not supported"
COMPAT_MODAL_BODY = (
    "No engine on this computer supports architecture {arch}, "
    "so loading after download will probably fail. Pull anyway?"
)
PULL_UNSUPPORTED_ARCH = "No engine on this computer supports architecture {arch}."
DEFAULT_VIEW = "Chat"
CATALOG_VIEW = "Catalog"
TASKS_VIEW = "Tasks"
WIKI_VIEW = "Wiki"
FLEET_VIEW = "Fleet"
SESSIONS_VIEW = "Sessions"
VIEW_UNKNOWN = "There is no view named {view}."
FLEET_TITLE = "Placement"
FLEET_STATE_AUTO = "auto"
FLEET_STATE_MANUAL = "manual"
FLEET_STATE_EDITED = "edited · ctrl+s or f5 to apply"
FLEET_STATE_REBUILDING = "rebuilding fleet…"
FLEET_SINGLE_GPU_NOTE = "One graphics card. Choose cpu to run a role on the processor."
FLEET_PAGE_INFO = "GPUs {first}-{last}  ·  page {page}/{pages}"
FLEET_GPU_PROBING = "probing GPUs…"
FLEET_NO_GPUS = "(no GPUs detected)"
# The backend the engine selected. An engine whose device probe never answered is a broken
# install and not a CPU host, so the line names that engine and the fix.
FLEET_ENGINE_BACKEND = "Engine backend: {backend}"
FLEET_ENGINE_BACKEND_UNANSWERED = (
    "Engine backend: unknown. The device probe of {engine} did not answer. "
)


def memory_stored_by(owner: str) -> str:
    """Who stored a memory, as a memory list shows it."""
    if owner == LOCAL_OWNER:
        return MEMORIES_FROM_YOU
    name = agent_name(owner)
    if name == MEMORIES_FROM_YOU:
        return MEMORIES_FROM_AGENT_NAMED.format(name=name)
    return name or MEMORIES_FROM_UNNAMED_AGENT


def backend_line(backend: EngineBackend, unanswered_engine: EngineName | None) -> str:
    """The line naming the engine backend; empty when the engine has no device listing."""
    if unanswered_engine is not None:
        return (
            FLEET_ENGINE_BACKEND_UNANSWERED.format(engine=unanswered_engine.value)
            + "Run "
            + engine_command("list", quote="`")
            + ". Then run "
            + remedy(Step.ENGINE, "`lilbee engine install`", command="install llama.cpp")
            + " to repair the engine."
        )
    if backend is EngineBackend.UNKNOWN:
        return ""
    return FLEET_ENGINE_BACKEND.format(backend=backend.value)


# Shown when the device probe failed outright (e.g. a wedged GPU driver), so the
# panel names the problem instead of sitting on the probing placeholder forever.
FLEET_GPU_PROBE_FAILED = Template("GPU probe failed: {reason}")
# Shown for a role that has no placement because its model isn't downloaded, so the
# empty slot reads as a fixable state instead of "GPU placement is broken".
FLEET_MODEL_NOT_DOWNLOADED = "{role}: {model} not downloaded, pull it to place it"
FLEET_ROLE_WITHOUT_ENGINE = Template("{role}: {notice}")
# Shown when an Intel GPU's utilization is unreadable only because intel_gpu_top
# lacks the CAP_PERFMON grant, so the muted "--" reads as a fixable state.
FLEET_INTEL_UTIL_GRANT = (
    "Intel GPU utilization needs a one-time grant: "
    "sudo setcap cap_perfmon+ep {binary}  (or Linux 6.5+ reads it with no setup)"
)
# Shown when intel_gpu_top is not installed at all: the i915 PMU covers kernels
# too old to publish fdinfo engine counters, so installing igt-gpu-tools is the
# only path to utilization there.
FLEET_INTEL_UTIL_INSTALL = (
    "Intel GPU utilization needs the igt-gpu-tools package "
    "(then: sudo setcap cap_perfmon+ep $(command -v intel_gpu_top))"
)


def intel_util_hint_text(hint: IntelUtilHint) -> str:
    """Localized fix instruction for an unreadable Intel util reading."""
    if hint.kind is IntelHintKind.GRANT and hint.binary is not None:
        return FLEET_INTEL_UTIL_GRANT.format(binary=hint.binary)
    return FLEET_INTEL_UTIL_INSTALL


FLEET_CMD_PREVIEW = "Preview"
FLEET_CMD_APPLY = "Apply"
FLEET_CMD_AUTO = "Auto"
FLEET_AUTO_ROW_REPLICAS = "{role}: an automatic row takes no replica count. Choose cpu to set one."
FLEET_PRESS_GONE = "{role}: the control you pressed is gone, so nothing changed."
FLEET_ENGINE_HEADER = "Engine"
FLEET_ENGINE_UNSET = "-"
FLEET_TAG_SPLIT = "split"
FLEET_TAG_SINGLE = "one card"
FLEET_HELP_ICON = "?"
# Single hover explanation for the whole drawer (kept friendly, no jargon).
FLEET_HELP_TOOLTIP = (
    "Top: how busy each GPU is right now.\n"
    "Grid: what runs on which GPU.\n"
    "  • chat is one model split across the highlighted cards (they work as one).\n"
    "  • embed/vision run as a full copy on each highlighted card.\n"
    "  • rerank runs on one card; pick a single GPU.\n"
    "  • cpu runs a role on the processor; auto plans a role on the cards left.\n"
    "Click a cell to change it, then Apply. Auto lets lilbee choose."
)
# The full nav-view universe in order. Single source for the view set: the
# settings bar pre-creates a tab per entry (toggling Wiki visibility at
# runtime), get_nav_views() gates Wiki, and app.get_views() derives its
# factory map from get_nav_views().
ALL_NAV_VIEWS: tuple[str, ...] = (
    DEFAULT_VIEW,
    CATALOG_VIEW,
    "Status",
    "Settings",
    TASKS_VIEW,
    WIKI_VIEW,
    FLEET_VIEW,
    SESSIONS_VIEW,
)


# A tab shows its number, and the count of running tasks in brackets.
TAB_LABEL = "{number} {name}"
TAB_LABEL_COUNT = "{number} {name} ({count})"
# The same on a narrow screen, where every column counts.
TAB_LABEL_NARROW = "{number}{name}"
TAB_LABEL_NARROW_COUNT = "{number}{name}({count})"
# The footer text for the keys that open a tab by its number.
NAV_JUMP_KEYS = "alt+number"
NAV_JUMP_DESCRIPTION = "Tabs"


def get_nav_views() -> list[str]:
    """Return the active nav view names, including Wiki when enabled."""
    return [v for v in ALL_NAV_VIEWS if v != WIKI_VIEW or cfg.wiki]


MODE_NORMAL = "NORMAL"
MODE_INSERT = "INSERT"
TASKBAR_HINT = "Press t for Tasks"
TASKBAR_HINT_INPUT = "Esc then t for Tasks"
CHAT_REASONING_FINISHED = "reasoning · {tokens} tokens"

STATUS_LOADING = "Loading..."
STATUS_DOCS_LOAD_FAILED = "(unable to read store)"
STATUS_DOCS_EMPTY = "(no documents yet)"
STATUS_DOCS_TITLE = "Documents"
STATUS_DOCS_MORE = "{count} loaded · keep scrolling for more"
TASKBAR_STARTING_WORKER = "Starting {labels} worker..."
TASKBAR_STARTING_WORKERS = "Starting {labels} workers..."
# Cold-start chat warm line: a spinner, the model being loaded, and the phase
# (with byte % while paging weights) so the held input reads as "loading {model}",
# not "stuck". The name is the model's display label, or this fallback before the
# warm has stamped which model it is loading.
TASKBAR_WARM_LINE = Template("warming up {name} · {detail}")
TASKBAR_WARM_FALLBACK_NAME = "chat"
TASKBAR_WARM_STARTING = "starting engine"
TASKBAR_WARM_READING = "reading weights {pct}%"
# Names the phase, like its two siblings above. "almost ready" predicted a
# finish time the engine has not promised, and was the one phase saying nothing
# about what is happening.
TASKBAR_WARM_LOADING = "loading into VRAM"

TASK_CENTER_TITLE = "Background Tasks"
TASK_CENTER_COUNTS = "{active} running  ·  {queued} queued  ·  {done} done"
TASK_CENTER_COUNTS_CANCELLING = "  ·  {cancelling} cancelling"
TASK_CENTER_HINT = "r refresh   c cancel   i details   C clear done   q back   j/k navigate"
TASK_CENTER_EMPTY_HEADLINE = "✓ all caught up"
TASK_CENTER_EMPTY_DETAIL = "no background tasks"
TASK_CENTER_DETAILS = "Details"
TASK_CENTER_HELP = (
    "Background task monitor.\n\n"
    "Press r to refresh, c to cancel the focused task, i for its file details."
)
TASKBAR_MULTIPLE = "[b]{count} tasks running[/b]"
TASKBAR_ONE = "[b]1 task running[/b]"
TASKBAR_QUEUED_COUNT = "{count} queued"
TASKBAR_ALL_DONE = "[b]Done[/b]"
TASKBAR_PARTIAL = "[b]Done, some files not fully read[/b]"
TASKBAR_FAILED = "[b]{count} task failed[/b]"
TASKBAR_FAILED_PLURAL = "[b]{count} tasks failed[/b]"
TASKBAR_SYNC_PENDING_ONE = "[b]1 doc to sync[/b] · S to sync"
TASKBAR_SYNC_PENDING_PLURAL = "[b]{count} docs to sync[/b] · S to sync"
TASKBAR_SYNC_PENDING_ONE_INPUT = "[b]1 doc to sync[/b] · Esc then S to sync"
TASKBAR_SYNC_PENDING_PLURAL_INPUT = "[b]{count} docs to sync[/b] · Esc then S to sync"
SYNC_CANCELLED_RESUME = "Sync cancelled. Press S to resume."
SYNC_EMBEDDING = "Embedding {file}"
SYNC_FILE_DONE = "Done: {file}"
SYNC_WAITING = "Waiting for the running sync"
SYNC_ENGINE_LOAD = "Loading the embedding model"
ADD_SYNCING_FILE = "Syncing {file}..."
ADD_PAGE_PROGRESS = "{status} page {current} of {total}"
ADD_FILE_DONE = "Done {file}"

SETTINGS_API_KEYS_WARNING = (
    "These keys are stored in plain text at {path}. "
    "Anything you send to these providers leaves your machine. "
    "Do not route sensitive documents from lilbee through them."
)
MODEL_BAR_CLOUD_PROVIDER_WARNING = (
    "Chat prompts are being sent to {provider}. Do not share sensitive data."
)
CHAT_MODE_SEARCH_LABEL = "Search"
CHAT_MODE_CHAT_LABEL = "Chat"
CHAT_MODE_TOGGLE_TOOLTIP = (
    "Search runs your question through document retrieval. "
    "Chat skips retrieval and answers directly. Click or press F3 to flip."
)
CHAT_MODE_TOGGLE_DISABLED_TOOLTIP = (
    "Search needs an embedding model. Press the pill to pick one from the catalog."
)
SEARCH_NEEDS_EMBEDDER = "Search needs an embedding model. Pick one to enable it."
SEARCH_EMBEDDER_UNAVAILABLE = (
    "Search needs its embedding model, and {model} is not available. "
    "Start its server, or pick another model."
)
CHAT_MODE_SEARCH_NO_RESULTS = "Search returned 0 results, falling back to chat for this turn."
CHAT_MODE_SET = "Mode: {label}"
MODEL_PICKER_TITLE_CHAT = "Pick a chat model"
MODEL_PICKER_TITLE_EMBED = "Pick an embedding model"
MODEL_PICKER_TITLE_VISION = "Pick a vision model"
MODEL_PICKER_TITLE_RERANK = "Pick a reranker model"
ENGINE_PICKER_TITLE = "Engine for the {role} model"
ENGINE_PICKER_SUBTITLE = "{model} ({format})"
ENGINE_PICKER_AUTO = "default (let lilbee choose)"
ENGINE_PICKER_AUTO_NOW = "default ({engine})"
ENGINE_PICKER_NOTE = "The engine is the program that runs the model file."
ENGINE_STATE_BUNDLED = "bundled"
ENGINE_STATE_INSTALLED = "installed"
ENGINE_STATE_DOWNLOAD = "download {size}"
ENGINE_STATE_NOT_INSTALLED = "not installed"
ENGINE_STATE_DIFFERS_FROM_PIN = "differs from the pin"
ENGINE_DOWNLOAD_TITLE = "Download {engine}?"
ENGINE_DOWNLOAD_MESSAGE = "Download {engine} ({size}) and use it for this model?"
ENGINE_DOWNLOAD_MESSAGE_NO_SIZE = "Download {engine} and use it for this model?"
ENGINE_TASK_NAME = "Install engine {engine}"
ENGINE_STATE_NO_DOWNLOAD = "no download yet"
ENGINE_STATE_BY_HAND = "install it yourself"
ENGINE_PICKER_NONE_SELECTABLE = "No engine can run this model now: {reasons}."
ENGINE_PICKER_NO_ENGINE = "No engine can load {model}."
ENGINE_PICKER_HINT = "Enter to choose, Esc to cancel"
ENGINE_KEY_HINT = "Press e to pick the engine for this model."
ENGINE_CHIP = "{role}: {engine}"
ENGINE_CHIP_NONE = "no engine"
ENGINE_LINE_LABEL = "engine:"
ENGINE_NEEDS = "▲ needs an engine"
ENGINE_NO_MODEL = "No {role} model is set. Pick a {role} model before you choose its engine."
ENGINE_USE_DONE = "{role} model {model} uses engine {engine}."
ENGINE_PREFER_DONE = "The preferred engine is {engine}."
ENGINE_CONFIRM_REFUSED = Template("{reason} Run the command again with {yes}.")
ENGINE_EMBED_CONFIRM_TITLE = "Change the embedding engine?"
ENGINE_EMBED_CONFIRM_MESSAGE = (
    "Library {library} holds {documents} documents. The new engine can make their vectors "
    "unusable by the index. Continue?"
)
ENGINE_EMBED_CANCELLED = "The engine is unchanged."
MODEL_PULL_CANCELLED = "Cancelled the pull of {ref}. Run the same command to start it again."
ENGINE_INSTALL_DONE = "Installed engine {build}."
ENGINE_DOWNLOAD_ONLY_MESSAGE = "Download {engine} ({size})?"
ENGINE_DOWNLOAD_ONLY_MESSAGE_NO_SIZE = "Download {engine}?"
ENGINE_REMOVE_TITLE = "Remove {build}?"
ENGINE_REMOVE_MESSAGE = "Remove {build} from this computer?"
ENGINE_REMOVE_IN_USE_MESSAGE = "{build} is used by {roles}. Remove it anyway?"
ENGINE_REMOVE_EMBED_MESSAGE = (
    "Library {library} holds {documents} documents. {build} runs the embedding model. "
    "Without it the vectors can become unusable by the index. Continue?"
)
SETTINGS_ENGINES_TAB = "Engines"
STATUS_ROLE_RUNNING = "running"
STATUS_ROLE_NOT_STARTED = "not started"
STATUS_ROLE_FAILED = "failed"
STATUS_ROLE_NO_ENGINE = "no engine"
STATUS_ROLE_REMOTE = "remote"
STATUS_ROLE_NOT_SET = "not set"
STATUS_NO_ENGINE_HINT = f"none. Type /settings and open the {SETTINGS_ENGINES_TAB} tab."
ENGINES_TABLE_TITLE = "Engines"
ENGINES_PREFERRED_LABEL = "Preferred engine"
ENGINES_HINT = "Press Enter on a row to install or remove that engine."
ENGINES_COL_ENGINE = "Engine"
ENGINES_COL_VERSION = "Version"
ENGINES_COL_BACKEND = "Backend"
ENGINES_COL_SIZE = "Size"
ENGINES_COL_STATE = "State"
ENGINES_COL_USED_BY = "Used by"
ENGINES_COL_ACTION = "Action"
ENGINES_USED_BY = "used by {roles}"
ENGINES_ACTION_INSTALL = "Install"
ENGINES_ACTION_REMOVE = "Remove"
ENGINES_NO_VALUE = "-"
ENGINES_EXPERIMENTAL = "experimental"
ENGINES_LOAD_FAILED = Template("The engine list could not be read: {error}")
MODEL_INFO_ENGINE_HEADING = "Engine"
MODEL_INFO_ENGINE_OTHERS = "Also loads it:"
MODEL_INFO_PICKER_TITLE = "Engine for this model"
MODEL_INFO_NO_ENGINE_CHOICE = "No other engine can load this model."
ENGINE_MODEL_USE_DONE = "Model {model} uses engine {engine}."
MODEL_VALUE_NONE = "(none)"
MODEL_PICKER_DISABLE_LABEL = "(disabled, no model)"
MODEL_PICKER_CHAT_TOOLTIP = "Model used to answer your questions. Click to pick a different one."
MODEL_PICKER_EMBED_TOOLTIP = (
    "Model used to vectorize search queries (Search mode). Click to pick a different one."
)
MODEL_PICKER_VISION_TOOLTIP = (
    "Optional. Model used to read scanned PDFs and images. Click to pick one or browse the catalog."
)
MODEL_PICKER_RERANK_TOOLTIP = (
    "Optional. Model used to sharpen search results. Click to pick one or browse the catalog."
)
MODEL_PICKER_BROWSE_CATALOG = "Browse catalog to download..."
MODEL_PICKER_SEARCH_PLACEHOLDER = "Search models..."

# Model bar (chat-screen, below the input)
MODEL_BAR_CHAT_LABEL = "Chat"
MODEL_BAR_EMBED_LABEL = "Embed"
MODEL_BAR_VISION_LABEL = "Vision"
MODEL_BAR_RERANK_LABEL = "Rerank"
MODEL_BAR_DISABLED = "disabled"
MODEL_BAR_NONE = "none, pick one"
MODEL_BAR_NOT_INSTALLED = "{name} (not installed)"
MODEL_BAR_NOT_INSTALLED_TOOLTIP = (
    "This model is not installed. Click to pick another, "
    "or press m to open the Catalog and install it."
)
MODEL_PICKER_TURN_OFF = "Turn off this model"
MODEL_PICKER_HINT = "Enter use · e or ctrl+l change engine · / search"
MODEL_PICKER_LATE_PICK_SKIPPED = "{model} is not used: the model changed after you picked it."
MODEL_PICKER_ENGINE_LABEL = "engine:"
MODEL_PICKER_ENGINE_DEFAULT = "(default)"
MODEL_PICKER_ENGINE_PICK = "(your pick)"
MODEL_PICKER_ENGINE_NONE = "none installed can load it"
MODEL_PICKER_ENGINE_UNCHOSEN = "none chosen, press ctrl+l"

# Settings Profile tab, the profile line, and the Apply and Save-as dialogs
PROFILE_TAB_LABEL = "Profile"
PROFILE_LINE_LABEL = PROFILE_TAB_LABEL
PROFILE_LINE_COUNT_ONE = "1 value set by you"
PROFILE_LINE_COUNT = "{count} values set by you"
PROFILE_TAB_TITLE = "profile"
PROFILE_TAB_HELP = (
    "Settings for ingest, OCR, chunking and search. Models, hardware and API keys stay as they are."
)
PROFILE_TESTED_ON = "Tested on: {text}"
PROFILE_CHANGES_TITLE = "Your changes"
PROFILE_CHANGES_HELP = "These values override {name} in this project."
PROFILE_CHANGES_NONE = "No values of yours override {name}."
PROFILE_COL_SETTING = "Setting"
PROFILE_COL_YOURS = "Your value"
PROFILE_COL_PROFILE = "Profile value"
PROFILE_COL_NOW = "Now"
PROFILE_COL_AFTER = "After"
PROFILE_COL_COST = "Cost"
PROFILE_VALUE_ON = "on"
PROFILE_VALUE_OFF = "off"
PROFILE_VALUE_NONE = "none"
PROFILE_ACTION_UPDATE = "Update {name}"
PROFILE_ACTION_SAVE_AS = "Save as new profile"
PROFILE_ACTION_DISCARD = "Discard my changes"
PROFILE_ACTION_REAPPLY = "Re-apply {name}"
PROFILE_APPLY_TITLE = "Switch to {name}?"
PROFILE_REAPPLY_TITLE = "Re-apply {name}?"
PROFILE_APPLY_CHANGES = "Changes"
PROFILE_APPLY_KEEPS = "Keeps your values"
PROFILE_APPLY_UNTOUCHED = "Models, hardware and API keys stay as they are."
PROFILE_APPLY_NOTHING = "Nothing changes; lilbee records the profile's name."
PROFILE_APPLY_REINDEX_ONE = "One change rebuilds the index of {files} files."
PROFILE_APPLY_REINDEX_MANY = "{count} changes rebuild the index of {files} files."
PROFILE_APPLY_SETS_REINDEX = "A rebuild applies the profile's settings that change the index."
PROFILE_APPLY_HELD_OUT = "A rebuild retries the files that lilbee holds out."
PROFILE_APPLY_REINDEX_LABEL = "Apply and reindex"
PROFILE_APPLY_LABEL = "Apply"
PROFILE_CANCEL_LABEL = "Cancel"
DIALOG_CLOSE_LABEL = "Close"
PROFILE_APPLIED = "Switched to {name}."
PROFILE_SAVE_TITLE = "Save as a new profile"
PROFILE_SAVE_PLACEHOLDER = "Profile name"
PROFILE_SAVE_TO = "Save to"
PROFILE_SAVE_GLOBAL = "All my projects (global folder)"
PROFILE_SAVE_PROJECT = "This project"
PROFILE_SAVE_EXPLAIN_NONE = "The new profile holds {name}'s values. This project switches to it."
PROFILE_SAVE_EXPLAIN_ONE = (
    "The new profile holds {name}'s values and your 1 change. "
    "This project switches to it, and your change stops showing as yours."
)
PROFILE_SAVE_EXPLAIN = (
    "The new profile holds {name}'s values and your {count} changes. "
    "This project switches to it, and your changes stop showing as yours."
)
PROFILE_SAVE_LABEL = "Save"
PROFILE_SAVED = "Saved {name} to {path}."
PROFILE_UPDATED = "Updated {name}."
PROFILE_DISCARDED = "Your values are gone; {name}'s values show through."
PROFILE_ALL_TITLE = "All profiles"
PROFILE_ALL_HELP = "Apply, duplicate, rename, delete, export or import any profile."
PROFILE_MANAGE_LABEL = "Manage profiles"
PROFILE_LIBRARY_TITLE = "Profiles"
PROFILE_LIBRARY_ACTIVE = "active"
PROFILE_LIBRARY_SHADOWED = "shadowed"
PROFILE_LIBRARY_BROKEN = Template("cannot load: {reason}")
PROFILE_LIBRARY_SHADOWED_NOTE = "Hidden by the {folder} profile with the same name."
PROFILE_LIBRARY_CHANGES = "Applying it changes"
PROFILE_LIBRARY_NO_CHANGES = "Applying it changes nothing."
PROFILE_LIBRARY_UNREACHABLE = (
    "The name {name} picks another file, so lilbee cannot act on the {folder} one. "
    "Rename or remove it in its folder."
)
PROFILE_KEY_APPLY = PROFILE_APPLY_LABEL
PROFILE_KEY_DUPLICATE = "Duplicate"
PROFILE_KEY_RENAME = "Rename"
PROFILE_KEY_DELETE = "Delete"
PROFILE_KEY_EXPORT = "Export"
PROFILE_KEY_IMPORT = "Import"
PROFILE_KEY_DUPLICATE_SHORT = "Dup"
PROFILE_KEY_RENAME_SHORT = "Ren"
PROFILE_KEY_DELETE_SHORT = "Del"
PROFILE_KEY_EXPORT_SHORT = "Exp"
PROFILE_KEY_IMPORT_SHORT = "Imp"
PROFILE_KEY_CLOSE = "Close"
PROFILE_DUPLICATE_TITLE = "Duplicate {name}"
PROFILE_DUPLICATE_EXPLAIN = "The copy keeps {name}'s values, description and credit."
PROFILE_DUPLICATE_INITIAL = "{name} copy"
PROFILE_SCAN_FAILED = Template("Could not read the profiles: {reason}")
PROFILE_RENAME_TITLE = "Rename {name}"
PROFILE_RENAME_EXPLAIN = "The file stays in its folder. This project follows the new name."
PROFILE_RENAMED = "Renamed {old} to {name}."
PROFILE_DELETE_TITLE = "Delete {name}?"
PROFILE_DELETE_MESSAGE = "This removes {path}. Projects that use it keep their recorded copy."
PROFILE_DELETED = "Deleted {path}."
PROFILE_PATH_PLACEHOLDER = "Path to a file or a folder"
PROFILE_PATH_EMPTY = "Type a path."
PROFILE_EXPORT_TITLE = "Export {name}"
PROFILE_EXPORT_EXPLAIN = "Writes a file anyone can import. Give a folder or a file path."
PROFILE_EXPORT_LABEL = PROFILE_KEY_EXPORT
PROFILE_EXPORTED = "Exported {name} to {path}."
PROFILE_IMPORT_TITLE = "Import a profile"
PROFILE_IMPORT_EXPLAIN = "Checks a profile file and copies it into a profile folder."
PROFILE_IMPORT_LABEL = PROFILE_KEY_IMPORT
PROFILE_IMPORTED = "Imported {name} to {path}."
SETTINGS_REINDEX_MESSAGE = (
    "The index was built with values you changed. Rebuild it so search uses the new values."
)

PROFILE_EFFECT_TEXT: dict[ProfileEffect, str] = {
    ProfileEffect.REINDEX: "reindex",
    ProfileEffect.NEW_FILES_ONLY: "new files only",
    ProfileEffect.NOW: "",
}
PROFILE_FOLDER_TEXT: dict[ProfileFolder, str] = {
    ProfileFolder.PROJECT: "Saved in this project.",
    ProfileFolder.GLOBAL: "Saved for all projects.",
    ProfileFolder.BUILTIN: "A built-in profile that ships with lilbee.",
}
PROFILE_FOLDER_TAG: dict[ProfileFolder, str] = {
    ProfileFolder.PROJECT: "project",
    ProfileFolder.GLOBAL: "global",
    ProfileFolder.BUILTIN: "built-in",
}
PROFILE_SAVE_FOLDER_TEXT: dict[ProfileFolder, str] = {
    ProfileFolder.GLOBAL: PROFILE_SAVE_GLOBAL,
    ProfileFolder.PROJECT: PROFILE_SAVE_PROJECT,
}
PROFILE_STATUS_PILL: dict[ProfileStatus, str] = {
    ProfileStatus.CURRENT: "",
    ProfileStatus.CHANGED: "file changed",
    ProfileStatus.MISSING: "file missing",
    ProfileStatus.BROKEN: "file broken",
}
PROFILE_NAME_PROBLEM_TEXT: dict[NameProblem, str] = {
    NameProblem.EMPTY: "Type a name for the profile.",
    NameProblem.INVALID: (
        "Use 1 to 40 ASCII letters, digits, spaces, hyphens, underscores, parentheses."
    ),
    NameProblem.RESERVED: "A built-in profile already has this name.",
    NameProblem.RESERVED_WORD: "This name already names a lilbee page or a Windows device.",
    NameProblem.TAKEN: "A profile in that folder already has this name.",
}

# /analyze, the analyze report, and the analyze tip on the /add hint
ANALYZE_STATUS_FINDING = "Finding files..."
ANALYZE_STATUS_READING = "Reading {done} of {total}: {file}"
ANALYZE_NOT_A_FOLDER = "{path} is not a folder."
ANALYZE_FAILED = Template("Analyze failed: {error}")
ANALYZE_TIP_HIDDEN = "The analyze tip is hidden for this project."
ANALYZE_DONE = "Analyze of {folder} finished. Type /analyze report to see it."
ANALYZE_NO_REPORT = "No analyze report yet. Run /analyze first."
ANALYZE_TITLE = "What's in {folder}"
ANALYZE_YOUR_DOCUMENTS = "your documents"
ANALYZE_READ = "Read {read} of {total} documents without OCR. No AI model runs."
ANALYZE_READ_COUNTED = (
    "Read {read} of {total} documents without OCR and counted {counted} code, image and "
    "archive files. No AI model runs."
)
ANALYZE_SAMPLED = "The documents are sampled evenly; analyze_max_files is {cap}."
ANALYZE_FOUND = "Found"
ANALYZE_FACT_TYPES = "File types"
ANALYZE_FACT_CODE = "Code"
ANALYZE_FACT_SCANS = "Scanned pages"
ANALYZE_FACT_TABLES = "Tables"
ANALYZE_FACT_LANGUAGES = "Languages"
ANALYZE_FACT_PDF_LENGTH = "Typical PDF length"
ANALYZE_FACT_TEXT_LENGTH = "Typical length"
ANALYZE_TYPE_COUNT = "{count} {kind}"
ANALYZE_SHARE_OF_FILES = "{share:.0%} of files"
ANALYZE_SHARE_OF_PAGES = "{share:.0%} of pages (a non-PDF file counts as one page)"
ANALYZE_TABLES_VALUE = "in {tables} of {files} PDFs"
ANALYZE_LANGUAGE_SHARE = "{name} {share:.0%}"
ANALYZE_LANGUAGES_TEXT = "{languages} (text files)"
ANALYZE_LANGUAGES_NONE = "none detected"
ANALYZE_PAGES_VALUE = "{pages:g} pages"
ANALYZE_CHARS_VALUE = "{chars:,.0f} characters"
ANALYZE_FAILED_TITLE = "Could not read"
ANALYZE_UNREADABLE_TITLE = "Could not open"
ANALYZE_COL_FOLDER = "Folder"
ANALYZE_COL_FILE = "File"
ANALYZE_COL_REASON = "Reason"
ANALYZE_COL_WHY = "Why"
ANALYZE_WHY_BUILTIN = "{builtin} sets it"
ANALYZE_RECOMMEND_TITLE = "Recommendation: {name}"
ANALYZE_RECOMMEND_DERIVED = (
    "{builtin}, with these changes. Apply saves it to your profiles and switches this "
    "project to it."
)
ANALYZE_RECOMMEND_BUILTIN = "{builtin} fits these files. Apply switches this project to it."
ANALYZE_PICKED = Template("Picked because {reason}.")
ANALYZE_NO_CHANGES = "Applying it changes nothing."
ANALYZE_KEEPS = "Keeps your values of {keys}."
ANALYZE_NOTES_TITLE = "Notes"
ANALYZE_SAVE_LABEL = "Save only"
ANALYZE_TIP_LABEL = "tip"
ANALYZE_TIP = (
    "This project uses the Default profile. Run /analyze on the same path first to pick "
    "settings for it, or /analyze off to hide this tip."
)


def profile_save_explain(name: str, count: int) -> str:
    """The Save-as note: what the new profile holds, worded for 0, 1 or many changes."""
    if count == 0:
        return PROFILE_SAVE_EXPLAIN_NONE.format(name=name)
    if count == 1:
        return PROFILE_SAVE_EXPLAIN_ONE.format(name=name)
    return PROFILE_SAVE_EXPLAIN.format(name=name, count=count)


def profile_count_text(count: int) -> str:
    """The profile line's count of values set by you; empty when there are none."""
    if count == 0:
        return ""
    return PROFILE_LINE_COUNT_ONE if count == 1 else PROFILE_LINE_COUNT.format(count=count)


def profile_rebuild_reason_text(reason: RebuildReason, count: int, files: int) -> str:
    """The Apply dialog's line on why it offers a rebuild; empty when there is nothing to say."""
    if reason is RebuildReason.HELD_OUT:
        return PROFILE_APPLY_HELD_OUT
    if reason is RebuildReason.SETS_REINDEX:
        return PROFILE_APPLY_SETS_REINDEX
    return profile_reindex_text(count, files) if files else ""


def settings_rebuild_text(reindex: bool, held_out: bool) -> str | None:
    """The rebuild question on leaving Settings: one text for both reasons, None for neither."""
    reasons = ((SETTINGS_REINDEX_MESSAGE, reindex), (PROFILE_APPLY_HELD_OUT, held_out))
    return " ".join(text for text, applies in reasons if applies) or None


def profile_reindex_text(count: int, files: int) -> str:
    """The Apply dialog's summary of the changes that rebuild the index."""
    if count == 1:
        return PROFILE_APPLY_REINDEX_ONE.format(files=files)
    return PROFILE_APPLY_REINDEX_MANY.format(count=count, files=files)
