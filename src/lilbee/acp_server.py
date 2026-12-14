"""Agent Client Protocol agent: lilbee chat for editors over stdio."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TextIO, cast
from uuid import uuid4

import acp
from acp import schema

from lilbee.app.config_follow import ConfigFileFollower
from lilbee.app.services import (
    follow_config_long_running,
    get_services,
    logged_services_build,
    loop_takes_signals,
)
from lilbee.app.settings import fill_empty_chat_model
from lilbee.app.version import get_version
from lilbee.core.config import cfg
from lilbee.core.config.context import request_config_scope
from lilbee.core.config.keys import PROVIDER_SWITCHING_KEYS
from lilbee.data.ingest.discovery import resolve_source_path_checked
from lilbee.retrieval.query import ChatMessage
from lilbee.runtime.asyncio_loop import run_main
from lilbee.runtime.progress import SseEvent
from lilbee.server import handlers
from lilbee.server.chat_dispatch import concurrency
from lilbee.sessions import (
    HUMAN_ORIGINS,
    MessageRole,
    Session,
    SessionMessage,
    SessionNotFoundError,
    SessionOrigin,
    SessionOwnershipError,
    StoredSourceRef,
    TitleSource,
    derive_title,
    message_with_refs,
    sessions_enabled,
)

log = logging.getLogger(__name__)

AGENT_NAME = "lilbee"
SESSION_SCOPE = "both"
NO_CHAT_MODEL = "No chat model is installed. Run `lilbee model pull` to install one, then retry."
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
STOP_END_TURN: Literal["end_turn"] = "end_turn"
STOP_CANCELLED: Literal["cancelled"] = "cancelled"
STDIN_BUFFER_BYTES = 50 * 1024 * 1024
"""Largest single message the agent reads from the client."""

_PARAGRAPH_BREAK = "\n\n"
_FRAME_SEPARATOR = "\n\n"
_FIELD_SEPARATOR = ": "


@dataclass
class _Conversation:
    """The state of one ACP session: its turns, its notes and the turn now running."""

    store_id: str | None
    history: list[ChatMessage] = field(default_factory=list)
    summary: str = ""
    titled: bool = False
    turn: asyncio.Task[Any] | None = None
    cancelled: bool = False


@dataclass(frozen=True)
class _Frame:
    """One decoded server-sent event of the chat stream."""

    event: str
    data: Any


def _decode_frames(chunk: str) -> list[_Frame]:
    """Split one chunk of the chat stream into its events."""
    frames: list[_Frame] = []
    for block in chunk.split(_FRAME_SEPARATOR):
        fields = dict(line.partition(_FIELD_SEPARATOR)[::2] for line in block.splitlines())
        if "event" in fields:
            frames.append(_Frame(fields["event"], json.loads(fields.get("data") or "null")))
    return frames


def _text_block(text: str) -> schema.TextContentBlock:
    return schema.TextContentBlock(type="text", text=text)


def _unknown_session(session_id: str) -> acp.RequestError:
    return acp.RequestError(JSONRPC_INVALID_PARAMS, f"No session with id {session_id!r}")


def _question_text(blocks: Sequence[Any]) -> str:
    """The question in a prompt; refuses every block that is not text."""
    texts: list[str] = []
    for block in blocks:
        if block.type != "text":
            raise acp.RequestError(
                JSONRPC_INVALID_PARAMS,
                f"The {block.type} block is not supported. lilbee reads text prompts only.",
            )
        texts.append(block.text)
    question = _PARAGRAPH_BREAK.join(texts)
    if not question.strip():
        raise acp.RequestError(JSONRPC_INVALID_PARAMS, "The prompt has no text.")
    return question


def _source_link(entry: dict[str, Any]) -> schema.ResourceContentBlock | None:
    """A resource link to the file of one source; None when the file is out of reach."""
    path = resolve_source_path_checked(entry["source"])
    if path is None:
        return None
    return schema.ResourceContentBlock(type="resource_link", name=entry["label"], uri=path.as_uri())


class _TurnRelay:
    """Relays the events of one chat turn to the client as session updates."""

    def __init__(self, client: acp.Client, session_id: str, conversation: _Conversation) -> None:
        self._client = client
        self._session_id = session_id
        self._conversation = conversation
        self.answer: list[str] = []
        self.refs: list[StoredSourceRef] = []
        self.failure = ""
        self._done = False
        self._handlers: dict[str, Callable[[Any], Awaitable[None]]] = {
            SseEvent.TOKEN: self._token,
            SseEvent.REASONING: self._reasoning,
            SseEvent.SOURCES: self._sources,
            SseEvent.COMPACTION: self._compaction,
            SseEvent.ERROR: self._error,
            SseEvent.DONE: self._finish,
        }

    async def relay(self, chunk: str) -> None:
        """Send the updates that one chunk of the stream stands for."""
        for frame in _decode_frames(chunk):
            handler = self._handlers.get(frame.event)
            if handler is not None:
                await handler(frame.data)

    async def _token(self, data: dict[str, Any]) -> None:
        self.answer.append(data["token"])
        await self._client.session_update(
            self._session_id, schema.AgentMessageChunk(content=_text_block(data["token"]))
        )

    async def _reasoning(self, data: dict[str, Any]) -> None:
        if cfg.show_reasoning:
            await self._client.session_update(
                self._session_id, schema.AgentThoughtChunk(content=_text_block(data["token"]))
            )

    async def _sources(self, data: list[dict[str, Any]]) -> None:
        links = await asyncio.to_thread(lambda: [_source_link(entry) for entry in data])
        for entry, link in zip(data, links, strict=True):
            self.refs.append(StoredSourceRef(entry["source"], entry.get("citation_number")))
            if link is not None:
                await self._client.session_update(
                    self._session_id, schema.AgentMessageChunk(content=link)
                )

    async def _compaction(self, data: dict[str, Any]) -> None:
        if data["summary"]:
            self._conversation.summary = data["summary"]

    async def _error(self, data: dict[str, Any]) -> None:
        if self._done:
            log.warning("The chat stream reported after its answer: %s", data["message"])
            return
        self.failure = data["message"]

    async def _finish(self, _data: Any) -> None:
        self._done = True


class LilbeeAgent:
    """The Agent Client Protocol agent: each prompt is one turn of lilbee's chat."""

    _client: acp.Client
    """The connection that carries the session updates; set before the first request."""

    def __init__(self, follower: ConfigFileFollower) -> None:
        self._follower = follower
        self._conversations: dict[str, _Conversation] = {}

    def on_connect(self, conn: acp.Client) -> None:
        """Keep the connection that carries the session updates."""
        self._client = conn

    async def initialize(self, **_kwargs: Any) -> schema.InitializeResponse:
        """Answer with the protocol version and the capabilities of lilbee."""
        return schema.InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_capabilities=schema.AgentCapabilities(
                load_session=True, prompt_capabilities=schema.PromptCapabilities()
            ),
            agent_info=schema.Implementation(name=AGENT_NAME, version=get_version()),
            auth_methods=[],
        )

    async def new_session(self, **_kwargs: Any) -> schema.NewSessionResponse:
        """Open a conversation, saved as a session when sessions are on."""
        store_id = await asyncio.to_thread(self._create_stored_session)
        session_id = store_id or uuid4().hex
        self._conversations[session_id] = _Conversation(store_id)
        return schema.NewSessionResponse(session_id=session_id)

    async def load_session(self, session_id: str, **_kwargs: Any) -> schema.LoadSessionResponse:
        """Reopen a saved session and replay its turns to the client."""
        session = await asyncio.to_thread(self._read_session, session_id)
        self._conversations[session_id] = _Conversation(
            session_id,
            history=[
                ChatMessage(role=message.role.value, content=message.content)
                for message in session.messages
            ],
            summary=session.summary,
            titled=True,
        )
        for message in session.messages:
            update = (
                schema.UserMessageChunk
                if message.role is MessageRole.USER
                else schema.AgentMessageChunk
            )
            await self._client.session_update(
                session_id, update(content=_text_block(message.content))
            )
        return schema.LoadSessionResponse()

    async def prompt(
        self, prompt: list[Any], session_id: str, **_kwargs: Any
    ) -> schema.PromptResponse:
        """Answer the prompt from the library and stream the answer to the client."""
        conversation = self._conversations.get(session_id)
        if conversation is None:
            raise _unknown_session(session_id)
        if conversation.turn is not None:
            raise acp.RequestError(
                JSONRPC_INVALID_REQUEST, f"Session {session_id!r} is already answering a prompt."
            )
        question = _question_text(prompt)
        turn = asyncio.ensure_future(self._answer(session_id, conversation, question))
        conversation.turn = turn
        conversation.cancelled = False
        try:
            await turn
        except (asyncio.CancelledError, acp.RequestError):
            # A cancel can reach the chat stream mid-read and surface there as a failure.
            if not conversation.cancelled:
                raise
        finally:
            conversation.turn = None
        return schema.PromptResponse(
            stop_reason=STOP_CANCELLED if conversation.cancelled else STOP_END_TURN
        )

    async def cancel(self, session_id: str, **_kwargs: Any) -> None:
        """Stop the prompt that the session is answering; an unknown session is ignored."""
        conversation = self._conversations.get(session_id)
        if conversation is not None and conversation.turn is not None:
            conversation.cancelled = True
            conversation.turn.cancel()

    @staticmethod
    def _create_stored_session() -> str | None:
        """Create the session file for a new conversation; None when sessions are off."""
        if not sessions_enabled():
            return None
        return get_services().session_store.create(
            model_ref=cfg.chat_model, scope=SESSION_SCOPE, origin=SessionOrigin.ACP
        )

    @staticmethod
    def _read_session(session_id: str) -> Session:
        """The saved session a conversation of any human surface may continue."""
        if not sessions_enabled():
            raise acp.RequestError(
                JSONRPC_INVALID_PARAMS,
                f"Session {session_id!r} cannot load: saved sessions are off.",
            )
        try:
            session = get_services().session_store.get(session_id)
        except SessionNotFoundError as exc:
            raise _unknown_session(session_id) from exc
        if session.meta.origin not in HUMAN_ORIGINS:
            raise _unknown_session(session_id)
        return session

    async def _answer(self, session_id: str, conversation: _Conversation, question: str) -> None:
        """Take the config changes of other processes, then run the turn on that config."""
        await self._follower.take()
        with request_config_scope():
            await self._run_turn(session_id, conversation, question)

    async def _run_turn(self, session_id: str, conversation: _Conversation, question: str) -> None:
        """Run one chat turn through the chat path the REST route uses, then save it."""
        if not cfg.chat_model:
            raise acp.RequestError(JSONRPC_INTERNAL_ERROR, NO_CHAT_MODEL)
        try:
            await concurrency.acquire_chat_slot_or_busy(
                get_services().provider.max_concurrent_chats()
            )
        except concurrency.ChatBusyError as exc:
            raise acp.RequestError(JSONRPC_INTERNAL_ERROR, str(exc)) from exc
        relay = _TurnRelay(self._client, session_id, conversation)
        try:
            stream = handlers.chat_stream(
                question,
                list(conversation.history),
                summary=conversation.summary,
                session_id=conversation.store_id,
            )
            async with contextlib.aclosing(stream):
                async for chunk in stream:
                    await relay.relay(chunk)
        finally:
            await concurrency.release_chat_slot()
        if relay.failure:
            raise acp.RequestError(JSONRPC_INTERNAL_ERROR, relay.failure)
        answer = "".join(relay.answer)
        conversation.history += [
            ChatMessage(role=MessageRole.USER.value, content=question),
            ChatMessage(role=MessageRole.ASSISTANT.value, content=answer),
        ]
        await asyncio.to_thread(_save_turn, conversation, question, answer, tuple(relay.refs))


def _save_turn(
    conversation: _Conversation, question: str, answer: str, refs: tuple[StoredSourceRef, ...]
) -> None:
    """Append the finished turn to the conversation's session; a failed save is logged."""
    if conversation.store_id is None:
        return
    store = get_services().session_store
    try:
        if not conversation.titled:
            store.set_title(conversation.store_id, derive_title(question), TitleSource.AUTO)
            conversation.titled = True
        user = SessionMessage(role=MessageRole.USER, content=question)
        store.add_message(conversation.store_id, user, surface=SessionOrigin.ACP)
        reply = message_with_refs(MessageRole.ASSISTANT, answer, refs)
        store.add_message(conversation.store_id, reply, surface=SessionOrigin.ACP)
    except (OSError, SessionNotFoundError, SessionOwnershipError):
        log.warning("Could not save the turn to session %s", conversation.store_id, exc_info=True)


def _stdout_after_start(protocol_out: TextIO) -> TextIO:
    """The stream that ``sys.stdout`` names once the protocol owns the real stdout."""
    return protocol_out if sys.platform == "win32" else sys.stderr


async def _claim_stdio() -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """Open the protocol streams on stdin and stdout; later stray writes go to stderr."""
    protocol_out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = protocol_out
    try:
        return await acp.stdio_streams(limit=STDIN_BUFFER_BYTES)
    finally:
        sys.stdout = _stdout_after_start(protocol_out)


async def _serve(follower: ConfigFileFollower) -> None:
    """Serve the protocol until stdin closes or a signal ends the process."""
    reader, writer = await _claim_stdio()
    with loop_takes_signals(asyncio.get_running_loop()):
        # The SDK routes by the methods the agent has; its Agent protocol lists optional ones.
        await acp.run_agent(cast("acp.Agent", LilbeeAgent(follower)), writer, reader)


def main() -> None:
    """Entry point for the stdio agent.

    The services build runs first, as in the MCP server. A failed build ends the start
    with the logged error and a non-zero exit.
    """
    follower = follow_config_long_running(PROVIDER_SWITCHING_KEYS, keeper="the server")
    with logged_services_build(log):
        for notice in fill_empty_chat_model():
            log.info("%s", notice)
        get_services()
    run_main(_serve(follower))
