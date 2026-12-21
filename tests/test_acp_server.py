"""The Agent Client Protocol agent: one prompt is one turn of lilbee's chat."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import acp
import pytest
from acp import schema

from lilbee import acp_server
from lilbee.acp_server import LilbeeAgent, _TurnRelay
from lilbee.core.config import cfg
from lilbee.core.config.keys import PROVIDER_SWITCHING_KEYS
from lilbee.server.chat_dispatch.concurrency import ChatBusyError
from lilbee.server.handlers.sse import sse_event
from lilbee.sessions import (
    MessageRole,
    SessionMessage,
    SessionOrigin,
    SessionStore,
    StoredSourceRef,
    TitleSource,
)

MODEL = "openai/test-model"
QUESTION = "How long does the starter rise?"


def _token(text: str) -> str:
    return sse_event("token", {"token": text})


def _reasoning(text: str) -> str:
    return sse_event("reasoning", {"token": text})


def _sources(*names: str) -> str:
    return sse_event(
        "sources",
        [
            {"source": name, "label": name, "citation_number": number}
            for number, name in enumerate(names, 1)
        ],
    )


DONE = sse_event("done", {})


class _Stream:
    """A chat stream that records whether the agent closed it, as a generator would be."""

    def __init__(self, *frames: str, then_wait: bool = False) -> None:
        self._frames = list(frames)
        self._then_wait = then_wait
        self.closed = False

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> str:
        if self._frames:
            return self._frames.pop(0)
        if self._then_wait:
            await asyncio.Event().wait()
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.closed = True


class _Client:
    """The editor side: records every session update the agent sends."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **_kwargs: Any) -> None:
        self.updates.append((session_id, update))

    def texts(self, kind: str = "agent_message_chunk") -> list[str]:
        return [
            u.content.text
            for _, u in self.updates
            if u.session_update == kind and u.content.type == "text"
        ]

    def links(self) -> list[Any]:
        return [u.content for _, u in self.updates if u.content.type == "resource_link"]

    def session_ids(self, kind: str) -> list[str]:
        return [sid for sid, u in self.updates if u.session_update == kind]


class _Follower:
    """Stands in for the config.toml follower and counts its takes."""

    def __init__(self) -> None:
        self.takes = 0

    async def take(self) -> None:
        self.takes += 1


class _Slots:
    """Stands in for the chat slot gate and records every acquire and release."""

    def __init__(self) -> None:
        self.acquired = 0
        self.released = 0
        self.capacities: list[int] = []
        self.refuse: Exception | None = None

    async def acquire(self, capacity: int, timeout: float | None = None) -> None:
        if self.refuse is not None:
            raise self.refuse
        self.capacities.append(capacity)
        self.acquired += 1

    async def release(self) -> None:
        self.released += 1


class _Rig:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cfg, "data_dir", tmp_path / "data")
        monkeypatch.setattr(cfg, "documents_dir", tmp_path / "docs")
        monkeypatch.setattr(cfg, "chat_model", MODEL)
        self.docs = tmp_path / "docs"
        self.docs.mkdir()
        self.store = SessionStore()
        self.client = _Client()
        self.follower = _Follower()
        self.slots = _Slots()
        self.agent = LilbeeAgent(self.follower)  # type: ignore[arg-type]
        self.agent.on_connect(self.client)  # type: ignore[arg-type]
        self.calls: list[dict[str, Any]] = []
        provider = SimpleNamespace(max_concurrent_chats=lambda: 3)
        services = SimpleNamespace(session_store=self.store, provider=provider)
        monkeypatch.setattr(acp_server, "get_services", lambda: services)
        monkeypatch.setattr(acp_server.concurrency, "acquire_chat_slot_or_busy", self.slots.acquire)
        monkeypatch.setattr(acp_server.concurrency, "release_chat_slot", self.slots.release)
        self._monkeypatch = monkeypatch
        self.stream_with(_token("ok"), DONE)

    def stream_with(self, *frames: str) -> None:
        async def script(question: str, history: list[Any], **kwargs: Any) -> AsyncIterator[str]:
            self.calls.append({"question": question, "history": history, **kwargs})
            for frame in frames:
                yield frame

        self.use_stream(script)

    def use_stream(self, script: Callable[..., AsyncIterator[str]]) -> None:
        self._monkeypatch.setattr(acp_server.handlers, "chat_stream", script)

    async def session(self) -> str:
        return (await self.agent.new_session(cwd="/work", mcp_servers=[])).session_id

    async def ask(self, session_id: str, text: str = QUESTION) -> schema.PromptResponse:
        return await self.agent.prompt(
            prompt=[schema.TextContentBlock(type="text", text=text)], session_id=session_id
        )


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Rig:
    return _Rig(tmp_path, monkeypatch)


class TestInitialize:
    async def test_names_lilbee_and_offers_session_load(self, rig: _Rig) -> None:
        reply = await rig.agent.initialize(protocol_version=1)
        assert reply.protocol_version == 1
        assert reply.agent_info is not None
        assert reply.agent_info.name == "lilbee"
        assert reply.agent_capabilities is not None
        assert reply.agent_capabilities.load_session is True
        assert reply.auth_methods == []

    async def test_refuses_attachments_in_its_capabilities(self, rig: _Rig) -> None:
        reply = await rig.agent.initialize(protocol_version=1)
        prompt_capabilities = reply.agent_capabilities.prompt_capabilities  # type: ignore[union-attr]
        assert (
            prompt_capabilities.image,  # type: ignore[union-attr]
            prompt_capabilities.audio,  # type: ignore[union-attr]
            prompt_capabilities.embedded_context,  # type: ignore[union-attr]
        ) == (False, False, False)


class TestNewSession:
    async def test_saves_a_session_owned_by_acp(self, rig: _Rig) -> None:
        session_id = await rig.session()
        meta = rig.store.get(session_id).meta
        assert (meta.origin, meta.model_ref, meta.scope) == (SessionOrigin.ACP, MODEL, "both")

    async def test_two_sessions_have_distinct_ids(self, rig: _Rig) -> None:
        first, second = await rig.session(), await rig.session()
        assert first and second and first != second

    async def test_saves_nothing_when_sessions_are_off(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", False)
        session_id = await rig.session()
        await rig.ask(session_id)
        assert session_id
        assert rig.store.list() == []


class TestPrompt:
    async def test_streams_each_token_then_ends_the_turn(self, rig: _Rig) -> None:
        rig.stream_with(_token("Hello "), _token("world"), DONE)
        response = await rig.ask(await rig.session())
        assert response.stop_reason == "end_turn"
        assert rig.client.texts() == ["Hello ", "world"]

    async def test_sends_a_link_to_each_cited_file(self, rig: _Rig) -> None:
        (rig.docs / "starter.md").write_text("rises 14 hours", encoding="utf-8")
        rig.stream_with(_token("14 hours [1]"), _sources("starter.md"), DONE)
        session_id = await rig.session()
        await rig.ask(session_id)
        [link] = rig.client.links()
        assert (link.name, link.uri) == ("starter.md", (rig.docs / "starter.md").resolve().as_uri())
        assert rig.client.session_ids("agent_message_chunk") == [session_id, session_id]

    async def test_a_source_outside_the_library_gets_no_link_but_is_kept(self, rig: _Rig) -> None:
        session_id = await rig.session()
        rig.stream_with(_token("x"), _sources("../outside.md"), DONE)
        await rig.ask(session_id)
        assert rig.client.links() == []
        saved = rig.store.get(session_id).messages[-1]
        assert saved.source_refs == (StoredSourceRef("../outside.md", 1),)

    async def test_a_source_file_removed_after_ingest_gets_no_link_but_is_kept(
        self, rig: _Rig
    ) -> None:
        (rig.docs / "gone.md").write_text("rises 14 hours", encoding="utf-8")
        session_id = await rig.session()
        (rig.docs / "gone.md").unlink()
        rig.stream_with(_token("14 hours [1]"), _sources("gone.md"), DONE)
        response = await rig.ask(session_id)
        assert response.stop_reason == "end_turn"
        assert rig.client.links() == []
        saved = rig.store.get(session_id).messages[-1]
        assert saved.source_refs == (StoredSourceRef("gone.md", 1),)

    async def test_the_second_prompt_carries_the_first_turn_as_history(self, rig: _Rig) -> None:
        rig.stream_with(_token("14 hours"), DONE)
        session_id = await rig.session()
        await rig.ask(session_id, "first question")
        await rig.ask(session_id, "second question")
        assert [call["question"] for call in rig.calls] == ["first question", "second question"]
        assert rig.calls[0]["history"] == []
        assert rig.calls[1]["history"] == [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "14 hours"},
        ]

    async def test_every_turn_stays_in_the_history_of_the_next(self, rig: _Rig) -> None:
        session_id = await rig.session()
        for question in ("one", "two", "three"):
            await rig.ask(session_id, question)
        assert [m["content"] for m in rig.calls[2]["history"]] == ["one", "ok", "two", "ok"]

    async def test_a_multi_token_answer_is_saved_and_kept_whole(self, rig: _Rig) -> None:
        rig.stream_with(_token("14 "), _token("hours"), _token(" [1]"), DONE)
        session_id = await rig.session()
        await rig.ask(session_id, "first")
        await rig.ask(session_id, "second")
        assert rig.calls[1]["history"][1]["content"] == "14 hours [1]"
        assert rig.store.get(session_id).messages[1].content == "14 hours [1]"

    async def test_the_slot_gate_gets_the_capacity_of_the_provider(self, rig: _Rig) -> None:
        await rig.ask(await rig.session())
        assert rig.slots.capacities == [3]

    async def test_the_session_is_titled_once_from_the_first_question(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        titles: list[tuple[str, TitleSource]] = []
        set_title = rig.store.set_title

        def record(session_id: str, title: str, source: TitleSource) -> None:
            titles.append((title, source))
            set_title(session_id, title, source)

        monkeypatch.setattr(rig.store, "set_title", record)
        session_id = await rig.session()
        await rig.ask(session_id, "first question")
        await rig.ask(session_id, "second question")
        assert titles == [("first question", TitleSource.AUTO)]
        assert rig.store.get(session_id).meta.title == "first question"

    async def test_the_turn_is_saved_only_while_acp_owns_the_session(
        self, rig: _Rig, caplog: pytest.LogCaptureFixture
    ) -> None:
        session_id = await rig.session()
        rig.store.transfer(session_id, SessionOrigin.MCP)
        with caplog.at_level(logging.WARNING, logger="lilbee.acp_server"):
            response = await rig.ask(session_id)
        assert response.stop_reason == "end_turn"
        assert rig.store.get(session_id).messages == ()
        assert f"Could not save the turn to session {session_id}" in caplog.text

    async def test_two_sessions_keep_their_own_history(self, rig: _Rig) -> None:
        first, second = await rig.session(), await rig.session()
        await rig.ask(first, "only in the first")
        await rig.ask(second, "only in the second")
        assert rig.calls[1]["history"] == []

    async def test_saves_the_turn_with_its_sources_and_a_title(self, rig: _Rig) -> None:
        rig.stream_with(_token("14 hours [1]"), _sources("starter.md"), DONE)
        session_id = await rig.session()
        await rig.ask(session_id)
        session = rig.store.get(session_id)
        assert [(m.role, m.content) for m in session.messages] == [
            (MessageRole.USER, QUESTION),
            (MessageRole.ASSISTANT, "14 hours [1]"),
        ]
        assert session.messages[1].source_refs == (StoredSourceRef("starter.md", 1),)
        assert session.meta.title == QUESTION

    async def test_hands_the_stored_session_to_the_chat_for_its_notes(self, rig: _Rig) -> None:
        session_id = await rig.session()
        await rig.ask(session_id)
        assert rig.calls[0]["session_id"] == session_id

    async def test_keeps_the_history_in_memory_when_sessions_are_off(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "sessions_enabled", False)
        session_id = await rig.session()
        await rig.ask(session_id, "first")
        await rig.ask(session_id, "second")
        assert rig.calls[0]["session_id"] is None
        assert len(rig.calls[1]["history"]) == 2

    async def test_a_new_summary_from_compaction_reaches_the_next_turn(self, rig: _Rig) -> None:
        summary = {"summary": "the starter rises 14 hours", "condensed": 2, "stranded": 0}
        rig.stream_with(sse_event("compaction", summary), _token("a"), DONE)
        session_id = await rig.session()
        await rig.ask(session_id)
        rig.stream_with(sse_event("compaction", {**summary, "summary": ""}), _token("b"), DONE)
        await rig.ask(session_id)
        await rig.ask(session_id)
        assert [call["summary"] for call in rig.calls] == [
            "",
            "the starter rises 14 hours",
            "the starter rises 14 hours",
        ]

    async def test_takes_the_config_changes_before_each_turn(self, rig: _Rig) -> None:
        session_id = await rig.session()
        await rig.ask(session_id)
        await rig.ask(session_id)
        assert rig.follower.takes == 2

    async def test_runs_the_turn_in_the_pinned_config_scope(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        @contextlib.contextmanager
        def scope() -> Iterator[None]:
            events.append("enter")
            yield
            events.append("exit")

        monkeypatch.setattr(acp_server, "request_config_scope", scope)
        session_id = await rig.session()
        await rig.ask(session_id)
        assert events == ["enter", "exit"]

    async def test_reasoning_goes_out_as_thought_only_when_shown(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rig.stream_with(_reasoning("thinking"), _token("answer"), DONE)
        session_id = await rig.session()
        await rig.ask(session_id)
        assert rig.client.texts("agent_thought_chunk") == []
        monkeypatch.setattr(cfg, "show_reasoning", True)
        await rig.ask(session_id)
        assert rig.client.texts("agent_thought_chunk") == ["thinking"]
        assert rig.client.session_ids("agent_thought_chunk") == [session_id]

    async def test_a_save_that_fails_is_logged_and_the_turn_still_ends(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def refuse(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(rig.store, "add_message", refuse)
        session_id = await rig.session()
        with caplog.at_level(logging.WARNING, logger="lilbee.acp_server"):
            response = await rig.ask(session_id)
        assert response.stop_reason == "end_turn"
        assert f"Could not save the turn to session {session_id}" in caplog.text


class TestPromptRefusals:
    async def test_an_unknown_session_is_invalid_params_naming_the_id(self, rig: _Rig) -> None:
        with pytest.raises(acp.RequestError, match="No session with id 'nope'") as raised:
            await rig.ask("nope")
        assert raised.value.code == -32602
        assert rig.calls == []

    async def test_an_image_block_is_refused_naming_its_kind(self, rig: _Rig) -> None:
        image = schema.ImageContentBlock(type="image", data="AAAA", mime_type="image/png")
        with pytest.raises(acp.RequestError, match="The image block is not supported") as raised:
            await rig.agent.prompt(prompt=[image], session_id=await rig.session())
        assert raised.value.code == -32602
        assert rig.calls == []

    async def test_a_prompt_with_no_text_is_refused(self, rig: _Rig) -> None:
        blank = schema.TextContentBlock(type="text", text="  ")
        with pytest.raises(acp.RequestError) as raised:
            await rig.agent.prompt(prompt=[blank], session_id=await rig.session())
        assert (raised.value.code, str(raised.value)) == (-32602, "The prompt has no text.")

    async def test_text_blocks_join_into_one_question(self, rig: _Rig) -> None:
        blocks = [schema.TextContentBlock(type="text", text=t) for t in ("one", "two")]
        await rig.agent.prompt(prompt=blocks, session_id=await rig.session())
        assert rig.calls[0]["question"] == "one\n\ntwo"

    async def test_no_chat_model_names_the_fix_and_asks_nothing(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "chat_model", "")
        with pytest.raises(acp.RequestError) as raised:
            await rig.ask(await rig.session())
        assert raised.value.code == -32603
        assert str(raised.value) == (
            "No chat model is installed. Run `lilbee model pull` to install one, then retry."
        )
        assert (rig.calls, rig.slots.acquired) == ([], 0)

    async def test_busy_chat_slots_fail_the_prompt_with_the_wait_message(self, rig: _Rig) -> None:
        rig.slots.refuse = ChatBusyError("Chat backend busy: all slots in use after 5s.")
        with pytest.raises(acp.RequestError, match="Chat backend busy") as raised:
            await rig.ask(await rig.session())
        assert raised.value.code == -32603
        assert rig.calls == []

    async def test_a_stream_error_fails_the_prompt_and_saves_nothing(self, rig: _Rig) -> None:
        text = "The chat model isn't installed. Pull it first."
        rig.stream_with(_token("partial"), sse_event("error", {"message": text}))
        session_id = await rig.session()
        with pytest.raises(acp.RequestError) as raised:
            await rig.ask(session_id)
        assert (raised.value.code, str(raised.value)) == (-32603, text)
        assert rig.store.get(session_id).messages == ()
        assert (rig.slots.acquired, rig.slots.released) == (1, 1)

    async def test_an_error_after_the_answer_is_logged_and_the_turn_ends(
        self, rig: _Rig, caplog: pytest.LogCaptureFixture
    ) -> None:
        late = sse_event("error", {"message": "The notes were not saved."})
        rig.stream_with(_token("answer"), DONE, late)
        with caplog.at_level(logging.WARNING, logger="lilbee.acp_server"):
            response = await rig.ask(await rig.session())
        assert response.stop_reason == "end_turn"
        assert "The chat stream reported after its answer: The notes were not saved." in caplog.text

    async def test_a_second_prompt_in_a_running_session_is_refused(self, rig: _Rig) -> None:
        blocked = asyncio.Event()

        async def slow(question: str, history: list[Any], **kwargs: Any) -> AsyncIterator[str]:
            yield _token("first")
            await blocked.wait()

        rig.use_stream(slow)
        session_id = await rig.session()
        running = asyncio.ensure_future(rig.ask(session_id))
        while not rig.client.updates:
            await asyncio.sleep(0)
        with pytest.raises(acp.RequestError, match="already answering") as raised:
            await rig.ask(session_id)
        assert raised.value.code == -32600
        await rig.agent.cancel(session_id)
        assert (await running).stop_reason == "cancelled"


class TestCancel:
    @staticmethod
    def _stalling(rig: _Rig) -> None:
        async def stall(question: str, history: list[Any], **kwargs: Any) -> AsyncIterator[str]:
            rig.calls.append({"question": question, "history": history})
            yield _token("first")
            await asyncio.Event().wait()

        rig.use_stream(stall)

    async def test_cancel_ends_the_running_prompt_as_cancelled_and_frees_the_slot(
        self, rig: _Rig
    ) -> None:
        self._stalling(rig)
        session_id = await rig.session()
        running = asyncio.ensure_future(rig.ask(session_id))
        while not rig.client.updates:
            await asyncio.sleep(0)
        await rig.agent.cancel(session_id)
        assert (await running).stop_reason == "cancelled"
        assert (rig.slots.acquired, rig.slots.released) == (1, 1)
        assert rig.store.get(session_id).messages == ()

    async def test_a_failure_that_the_cancel_causes_still_ends_as_cancelled(
        self, rig: _Rig
    ) -> None:
        async def failing_on_cancel(
            question: str, history: list[Any], **kwargs: Any
        ) -> AsyncIterator[str]:
            yield _token("first")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                yield sse_event("error", {"message": "generator already executing"})

        rig.use_stream(failing_on_cancel)
        session_id = await rig.session()
        running = asyncio.ensure_future(rig.ask(session_id))
        while not rig.client.updates:
            await asyncio.sleep(0)
        await rig.agent.cancel(session_id)
        assert (await running).stop_reason == "cancelled"
        assert (rig.slots.acquired, rig.slots.released) == (1, 1)

    async def test_the_session_answers_again_after_a_cancel(self, rig: _Rig) -> None:
        self._stalling(rig)
        session_id = await rig.session()
        running = asyncio.ensure_future(rig.ask(session_id))
        while not rig.client.updates:
            await asyncio.sleep(0)
        await rig.agent.cancel(session_id)
        await running
        rig.stream_with(_token("again"), DONE)
        response = await rig.ask(session_id, "next")
        assert response.stop_reason == "end_turn"
        assert rig.calls[-1]["history"] == []

    async def test_the_chat_stream_is_closed_when_the_turn_ends(self, rig: _Rig) -> None:
        stream = _Stream(_token("a"), DONE)
        rig.use_stream(lambda *_args, **_kwargs: stream)
        await rig.ask(await rig.session())
        assert stream.closed

    async def test_the_chat_stream_is_closed_when_a_cancel_lands_mid_relay(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = _Stream(_token("a"), _token("b"), DONE)
        rig.use_stream(lambda *_args, **_kwargs: stream)
        reached = asyncio.Event()

        async def hold(*_args: Any, **_kwargs: Any) -> None:
            reached.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(rig.client, "session_update", hold)
        session_id = await rig.session()
        running = asyncio.ensure_future(rig.ask(session_id))
        await reached.wait()
        await rig.agent.cancel(session_id)
        assert (await running).stop_reason == "cancelled"
        assert stream.closed
        assert (rig.slots.acquired, rig.slots.released) == (1, 1)

    async def test_cancel_for_an_unknown_session_does_nothing(self, rig: _Rig) -> None:
        assert await rig.agent.cancel("nope") is None

    async def test_cancel_for_an_idle_session_does_nothing(self, rig: _Rig) -> None:
        session_id = await rig.session()
        assert await rig.agent.cancel(session_id) is None
        assert (await rig.ask(session_id)).stop_reason == "end_turn"

    async def test_a_cancel_of_the_whole_task_is_not_a_cancelled_turn(self, rig: _Rig) -> None:
        self._stalling(rig)
        running = asyncio.ensure_future(rig.ask(await rig.session()))
        while not rig.client.updates:
            await asyncio.sleep(0)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert (rig.slots.acquired, rig.slots.released) == (1, 1)


class TestLoadSession:
    def _saved(self, rig: _Rig, origin: SessionOrigin = SessionOrigin.TUI) -> str:
        session_id = rig.store.create(MODEL, "both", origin)
        rig.store.add_message(session_id, SessionMessage(MessageRole.USER, "earlier question"))
        rig.store.add_message(session_id, SessionMessage(MessageRole.ASSISTANT, "earlier answer"))
        rig.store.set_summary(session_id, "earlier notes")
        return session_id

    async def test_replays_the_turns_as_user_and_agent_chunks(self, rig: _Rig) -> None:
        session_id = self._saved(rig)
        await rig.agent.load_session(session_id=session_id, cwd="/work")
        assert rig.client.texts("user_message_chunk") == ["earlier question"]
        assert rig.client.texts() == ["earlier answer"]
        assert rig.client.session_ids("user_message_chunk") == [session_id]
        assert rig.client.session_ids("agent_message_chunk") == [session_id]

    async def test_a_loaded_session_continues_with_its_history_and_notes(self, rig: _Rig) -> None:
        session_id = self._saved(rig)
        title = rig.store.get(session_id).meta.title
        await rig.agent.load_session(session_id=session_id, cwd="/work")
        await rig.ask(session_id, "next question")
        assert rig.calls[0]["history"] == [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
        ]
        assert rig.calls[0]["summary"] == "earlier notes"
        session = rig.store.get(session_id)
        assert [m.content for m in session.messages][-2:] == ["next question", "ok"]
        assert session.meta.title == title

    async def test_a_session_of_another_human_surface_loads(self, rig: _Rig) -> None:
        session_id = self._saved(rig, SessionOrigin.HTTP)
        await rig.agent.load_session(session_id=session_id, cwd="/work")
        assert rig.client.texts() == ["earlier answer"]

    async def test_an_unknown_id_is_invalid_params_naming_the_id(self, rig: _Rig) -> None:
        with pytest.raises(acp.RequestError, match="No session with id 'nope'") as raised:
            await rig.agent.load_session(session_id="nope", cwd="/work")
        assert raised.value.code == -32602

    async def test_an_agent_session_answers_as_if_unknown(self, rig: _Rig) -> None:
        session_id = self._saved(rig, SessionOrigin.MCP)
        with pytest.raises(acp.RequestError, match=f"No session with id '{session_id}'"):
            await rig.agent.load_session(session_id=session_id, cwd="/work")
        assert rig.client.updates == []

    async def test_refuses_when_saved_sessions_are_off(
        self, rig: _Rig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        session_id = self._saved(rig)
        monkeypatch.setattr(cfg, "sessions_enabled", False)
        with pytest.raises(acp.RequestError, match="saved sessions are off") as raised:
            await rig.agent.load_session(session_id=session_id, cwd="/work")
        assert raised.value.code == -32602


class TestFrames:
    async def test_a_chunk_with_two_tokens_sends_both(self, rig: _Rig) -> None:
        relay = _TurnRelay(rig.client, "s", acp_server._Conversation(None))  # type: ignore[arg-type]
        await relay.relay(_token("a\n\nb") + _token("c"))
        assert rig.client.texts() == ["a\n\nb", "c"]

    async def test_an_event_the_agent_does_not_relay_sends_nothing(self, rig: _Rig) -> None:
        relay = _TurnRelay(rig.client, "s", acp_server._Conversation(None))  # type: ignore[arg-type]
        await relay.relay(sse_event("compacting", {}) + sse_event("memory_extracted", {}))
        assert rig.client.updates == []


class TestStdio:
    def test_the_protocol_keeps_stdout_only_on_windows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        protocol_out: Any = object()
        monkeypatch.setattr(sys, "platform", "win32")
        assert acp_server._stdout_after_start(protocol_out) is protocol_out
        monkeypatch.setattr(sys, "platform", "linux")
        assert acp_server._stdout_after_start(protocol_out) is sys.stderr

    @staticmethod
    @contextlib.asynccontextmanager
    async def _claimed(
        monkeypatch: pytest.MonkeyPatch,
    ) -> AsyncIterator[tuple[Any, Any, Any, Any, Any]]:
        """Claim fake stdio pipes; yield the reader and writer, the stdout and stderr streams."""
        out_read, out_write = os.pipe()
        err_read, err_write = os.pipe()
        in_read, in_write = os.pipe()
        fake_out = os.fdopen(out_write, "w", encoding="utf-8")
        fake_err = os.fdopen(err_write, "w", encoding="utf-8")
        fake_in = os.fdopen(in_read, "r", encoding="utf-8")
        monkeypatch.setattr(sys, "stdout", fake_out)
        monkeypatch.setattr(sys, "stderr", fake_err)
        monkeypatch.setattr(sys, "stdin", fake_in)
        reader, writer = await acp_server._claim_stdio()
        try:
            yield reader, writer, (out_read, err_read, in_write), fake_out, fake_err
        finally:
            writer.close()
            # The Windows reader thread holds fake_in's lock inside readline until stdin ends.
            os.close(in_write)
            for stream in (fake_out, fake_err, fake_in):
                stream.close()
            for fd in (out_read, err_read):
                os.close(fd)

    async def test_the_protocol_owns_stdout_and_stray_writes_go_to_stderr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with self._claimed(monkeypatch) as (reader, writer, fds, fake_out, _fake_err):
            out_read, err_read, _in_write = fds
            writer.write(b"protocol\n")
            await writer.drain()
            os.write(fake_out.fileno(), b"stray\n")
            assert os.read(out_read, 64) == b"protocol\n"
            assert os.read(err_read, 64) == b"stray\n"
            assert reader is not None

    @pytest.mark.parametrize("platform", ["linux", "win32"])
    async def test_stdout_after_the_start_is_where_the_platform_needs_it(
        self, monkeypatch: pytest.MonkeyPatch, platform: str
    ) -> None:
        """POSIX sends stray prints to stderr; win32 keeps the protocol stream the SDK writes to."""
        seen: list[Any] = []

        async def streams(**_kwargs: Any) -> tuple[Any, Any]:
            seen.append(sys.stdout)
            return object(), object()

        monkeypatch.setattr(acp_server.acp, "stdio_streams", streams)
        monkeypatch.setattr(sys, "platform", platform)
        out_read, out_write = os.pipe()
        err_read, err_write = os.pipe()
        fake_out = os.fdopen(out_write, "w", encoding="utf-8")
        fake_err = os.fdopen(err_write, "w", encoding="utf-8")
        monkeypatch.setattr(sys, "stdout", fake_out)
        monkeypatch.setattr(sys, "stderr", fake_err)
        try:
            await acp_server._claim_stdio()
            after = sys.stdout
            assert seen[0] is not fake_out
            assert after is (seen[0] if platform == "win32" else fake_err)
        finally:
            for stream in (seen[0], fake_out, fake_err):
                stream.close()
            os.close(out_read)
            os.close(err_read)

    async def test_the_stdin_limit_admits_a_prompt_line_of_a_megabyte(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        line = b"x" * 1_000_000 + b"\n"
        async with self._claimed(monkeypatch) as (reader, _writer, fds, _out, _err):
            in_write = os.fdopen(fds[2], "wb", closefd=False)
            sender = asyncio.ensure_future(
                asyncio.to_thread(lambda: (in_write.write(line), in_write.flush()))
            )
            received = await asyncio.wait_for(reader.readline(), 20)
            await sender
            in_write.close()
        assert received == line

    async def test_the_protocol_stream_is_utf8_text_on_a_duplicate_of_stdout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        opened: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        real = os.fdopen

        def spy(*args: Any, **kwargs: Any) -> Any:
            opened.append((args[1:], kwargs))
            return real(*args, **kwargs)

        monkeypatch.setattr(acp_server.os, "fdopen", spy)
        async with self._claimed(monkeypatch):
            pass
        assert opened[-1] == (("w",), {"encoding": "utf-8"})


class TestBoot:
    async def test_serving_runs_the_agent_on_the_claimed_streams_with_signals_routed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reader, writer = object(), object()
        seen: dict[str, Any] = {}
        events: list[str] = []

        async def claim() -> tuple[object, object]:
            return reader, writer

        async def run(agent: Any, output: Any, input_: Any) -> None:
            seen.update(agent=agent, output=output, input=input_)

        @contextlib.contextmanager
        def signals(loop: asyncio.AbstractEventLoop) -> Iterator[None]:
            events.append("routed" if loop is asyncio.get_running_loop() else "wrong loop")
            yield

        follower = _Follower()
        monkeypatch.setattr(acp_server, "_claim_stdio", claim)
        monkeypatch.setattr(acp_server.acp, "run_agent", run)
        monkeypatch.setattr(acp_server, "loop_takes_signals", signals)
        await acp_server._serve(follower)  # type: ignore[arg-type]
        assert isinstance(seen["agent"], LilbeeAgent)
        assert seen["agent"]._follower is follower
        assert (seen["output"], seen["input"]) == (writer, reader)
        assert events == ["routed"]

    def test_main_builds_the_services_before_it_serves(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        steps: list[str] = []
        follower = _Follower()

        def follow(hold: frozenset[str], *, keeper: str) -> _Follower:
            steps.append(f"follow {keeper}")
            assert hold == PROVIDER_SWITCHING_KEYS
            return follower

        @contextlib.contextmanager
        def build(log: logging.Logger) -> Iterator[None]:
            steps.append("build")
            assert log is acp_server.log
            yield

        def serve(taken: Any) -> str:
            assert taken is follower
            return "serving"

        monkeypatch.setattr(acp_server, "follow_config_long_running", follow)
        monkeypatch.setattr(acp_server, "logged_services_build", build)
        monkeypatch.setattr(acp_server, "fill_empty_chat_model", lambda: ["Chat model set."])
        monkeypatch.setattr(acp_server, "get_services", lambda: steps.append("services"))
        monkeypatch.setattr(acp_server, "_serve", serve)
        monkeypatch.setattr(acp_server, "run_main", lambda coroutine: steps.append(coroutine))
        with caplog.at_level(logging.INFO, logger="lilbee.acp_server"):
            acp_server.main()
        assert steps == ["follow the server", "build", "services", "serving"]
        assert "Chat model set." in caplog.text


@contextlib.asynccontextmanager
async def _wire(rig: _Rig) -> AsyncIterator[acp.ClientSideConnection]:
    """The agent and a client joined by a socket pair, speaking JSON-RPC as an editor would."""
    agent_sock, client_sock = socket.socketpair()
    agent_reader, agent_writer = await asyncio.open_connection(sock=agent_sock)
    client_reader, client_writer = await asyncio.open_connection(sock=client_sock)
    serving = asyncio.ensure_future(acp.run_agent(rig.agent, agent_writer, agent_reader))
    connection = acp.connect_to_agent(rig.client, client_writer, client_reader)  # type: ignore[arg-type]
    try:
        yield connection
    finally:
        client_writer.close()
        await asyncio.wait_for(serving, 10)
        await connection.close()


class TestWire:
    async def test_a_client_runs_a_whole_conversation(self, rig: _Rig) -> None:
        rig.stream_with(_token("14 "), _token("hours"), DONE)
        async with _wire(rig) as connection:
            init = await connection.initialize(protocol_version=1)
            new = await connection.new_session(cwd="/work", mcp_servers=[])
            reply = await connection.prompt(
                session_id=new.session_id,
                prompt=[schema.TextContentBlock(type="text", text=QUESTION)],
            )
        assert (init.protocol_version, init.agent_info.name) == (1, "lilbee")  # type: ignore[union-attr]
        assert reply.stop_reason == "end_turn"
        assert rig.client.texts() == ["14 ", "hours"]
        assert rig.store.get(new.session_id).messages[0].content == QUESTION

    async def test_an_unknown_session_comes_back_as_code_32602(self, rig: _Rig) -> None:
        async with _wire(rig) as connection:
            with pytest.raises(acp.RequestError, match="nope") as raised:
                await connection.prompt(
                    session_id="nope", prompt=[schema.TextContentBlock(type="text", text="hi")]
                )
        assert raised.value.code == -32602

    async def test_a_cancel_over_the_wire_ends_the_prompt_as_cancelled(self, rig: _Rig) -> None:
        async def stall(question: str, history: list[Any], **kwargs: Any) -> AsyncIterator[str]:
            yield _token("first")
            await asyncio.Event().wait()

        rig.use_stream(stall)
        async with _wire(rig) as connection:
            new = await connection.new_session(cwd="/work", mcp_servers=[])
            running = asyncio.ensure_future(
                connection.prompt(
                    session_id=new.session_id,
                    prompt=[schema.TextContentBlock(type="text", text=QUESTION)],
                )
            )
            while not rig.client.updates:
                await asyncio.sleep(0.01)
            await connection.cancel(session_id=new.session_id)
            reply = await asyncio.wait_for(running, 10)
        assert reply.stop_reason == "cancelled"

    async def test_a_method_the_agent_does_not_offer_is_method_not_found(self, rig: _Rig) -> None:
        async with _wire(rig) as connection:
            with pytest.raises(acp.RequestError) as raised:
                await connection.list_sessions()
        assert raised.value.code == -32601
