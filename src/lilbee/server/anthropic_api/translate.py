"""Translation between Anthropic Messages models and the canonical types."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from enum import StrEnum
from typing import Any, Literal, TypeGuard

from lilbee.core.client_text import for_client
from lilbee.core.config.enums import ReasoningMode
from lilbee.providers.reasoning import SplitItem, ThinkTagSplitter, split_think_tags
from lilbee.server.anthropic_api.models import (
    _THINKING_DISABLED,
    AnthropicEventType,
    AnthropicMessage,
    AnthropicThinking,
    AnthropicTool,
    AnthropicToolChoice,
    AnthropicUsage,
    ContentBlockParam,
    CountTokensRequest,
    ImageBlockParam,
    MessagesRequest,
    MessagesResponse,
    SystemTextBlock,
    TextBlockParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
    UnknownBlockParam,
    _PromptBody,
)
from lilbee.server.chat_dispatch.canonical import (
    CanonicalChatRequest,
    CanonicalMessage,
    CanonicalResponse,
    CanonicalStreamEvent,
    CanonicalTool,
    CanonicalToolChoice,
    CanonicalUsage,
    ContentBlock,
    ContentBlockDelta,
    ContentBlockStart,
    ContentBlockStop,
    ImageBlock,
    MessageDelta,
    StopReason,
    TextBlock,
    TextDelta,
    ThinkingBlock,
    ThinkingDelta,
    ToolResultBlock,
    ToolUseBlock,
    image_block,
    text_of,
    thinking_parts_of,
)

_TOOL_CHOICE_NAME_REQUIRED = 'tool_choice type "tool" requires a name.'


class _BlockKind(StrEnum):
    """Kind of the mapper's open output block."""

    THINKING = "thinking"
    TEXT = "text"
    TOOL = "tool"


_ANTHROPIC_CHOICE_MODES: dict[str, str] = {
    "auto": "auto",
    "any": "any",
    "none": "none",
}


def resolve_reasoning_mode(
    thinking: AnthropicThinking | None, *, default: ReasoningMode
) -> ReasoningMode:
    """Pick the reasoning mode for one call from the request and the setting.

    Thinking is opt-in per request, as on the Anthropic API: a body with no
    ``thinking`` gets none, whatever the setting presents it as. The setting
    says how to present thinking a request asked for, and ``off`` refuses it
    outright, so a request can only tighten.
    """
    if default is ReasoningMode.OFF:
        return ReasoningMode.OFF
    if thinking is None or thinking.type == _THINKING_DISABLED:
        return ReasoningMode.OFF
    return default


def count_tokens_to_canonical_request(
    request: CountTokensRequest, *, mode: ReasoningMode = ReasoningMode.SEPARATE
) -> CanonicalChatRequest:
    """Translate a validated ``CountTokensRequest`` to the canonical request.

    The count_tokens contract carries no sampling or streaming fields, so the
    result is the prompt translation alone.
    """
    return _canonical_prompt(request, mode=mode)


def messages_to_canonical_request(
    request: MessagesRequest, *, mode: ReasoningMode = ReasoningMode.SEPARATE
) -> CanonicalChatRequest:
    """Translate a validated ``MessagesRequest`` to the canonical request."""
    return replace(
        _canonical_prompt(request, mode=mode),
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        max_tokens=request.max_tokens,
        stop=list(request.stop_sequences) if request.stop_sequences else None,
        stream=request.stream,
        reasoning_budget_tokens=_budget_tokens(request.thinking),
    )


def _budget_tokens(thinking: AnthropicThinking | None) -> int | None:
    """The thinking budget this request asks for; ``disabled`` carries none."""
    if thinking is None or thinking.type == _THINKING_DISABLED:
        return None
    return thinking.budget_tokens


def _canonical_prompt(request: _PromptBody, *, mode: ReasoningMode) -> CanonicalChatRequest:
    """Translate the fields that decide the rendered prompt.

    Both request bodies carry these fields and both routes translate them here,
    so a field added to the prompt reaches the chat call and the count together.
    """
    return CanonicalChatRequest(
        model=request.model,
        messages=_canonical_messages(request.messages),
        dropped_images=_count_unread_images(request.messages),
        system=_system_text(request.system),
        tools=_tools_from_request(request.tools),
        tool_choice=_tool_choice_from_request(request.tool_choice),
        # OFF asks the template to skip thinking; the other modes only change
        # presentation, so the template default stands.
        think=False if mode is ReasoningMode.OFF else None,
    )


def _is_image(block: object) -> TypeGuard[ImageBlockParam | UnknownBlockParam]:
    """True for an image block, including one whose source did not validate."""
    return isinstance(block, ImageBlockParam) or (
        isinstance(block, UnknownBlockParam) and block.type == "image"
    )


def _count_unread_images(messages: list[AnthropicMessage]) -> int:
    """Image blocks no model reads: every image outside a user turn, tool results included."""
    total = 0
    for msg in messages:
        if msg.role == "user" or isinstance(msg.content, str):
            continue
        for block in msg.content:
            if _is_image(block):
                total += 1
            elif isinstance(block, ToolResultBlockParam) and isinstance(block.content, list):
                total += sum(_is_image(part) for part in block.content)
    return total


def _canonical_messages(messages: list[AnthropicMessage]) -> list[CanonicalMessage]:
    """Fan a request's messages out to the canonical message list."""
    out: list[CanonicalMessage] = []
    for msg in messages:
        out.extend(_canonical_messages_for(msg))
    return out


def _system_text(system: str | list[SystemTextBlock] | None) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system or None
    joined = "\n\n".join(block.text for block in system)
    return joined or None


def _canonical_messages_for(msg: AnthropicMessage) -> list[CanonicalMessage]:
    """Fan one Anthropic message out to canonical messages.

    Tool results become their own ``role: "tool"`` messages, emitted before
    the user's text so the provider sees results adjacent to the calls they
    answer. Unknown blocks (replayed thinking) are dropped. A mid-conversation
    ``system`` message becomes a system-reminder user turn -- Anthropic's own
    documented degradation for models without the operator channel, and it
    keeps the canonical layer's role set unchanged.
    """
    if msg.role == "system":
        text = _message_text(msg)
        if not text:
            return []
        return [
            CanonicalMessage.from_string(
                role="user", text=f"<system-reminder>\n{text}\n</system-reminder>"
            )
        ]
    if isinstance(msg.content, str):
        if not msg.content:
            return []
        return [CanonicalMessage.from_string(role=msg.role, text=msg.content)]
    return _block_messages(msg.role, msg.content)


def _block_messages(
    role: Literal["user", "assistant"], content: list[ContentBlockParam]
) -> list[CanonicalMessage]:
    """Canonical messages for a block-form user or assistant message."""
    tool_messages: list[CanonicalMessage] = []
    blocks: list[ContentBlock] = []
    for block in content:
        if isinstance(block, TextBlockParam):
            blocks.append(TextBlock(text=block.text))
        elif isinstance(block, ToolUseBlockParam):
            blocks.append(ToolUseBlock(id=block.id, name=block.name, input=block.input))
        elif isinstance(block, ToolResultBlockParam):
            tool_messages.append(_tool_result_message(block, keep_images=role == "user"))
        elif role == "user" and _is_image(block):
            blocks.append(_image_from_block(block))
        # Unknown blocks, and images outside a user turn, have no canonical form; they are dropped.

    out = tool_messages
    if blocks:
        out = [*tool_messages, CanonicalMessage(role=role, content=blocks)]
    return out


def _image_from_block(block: ImageBlockParam | UnknownBlockParam) -> ImageBlock:
    """The image *block* carries, or ``ValueError`` for a source the server will not read."""
    source = block.source if isinstance(block, ImageBlockParam) else {}
    kind = source.get("type")
    if kind == "url":
        raise for_client(
            ValueError(
                "An image given as a URL is not supported. "
                'Send the image as base64 with source type "base64"; '
                "the server does not fetch URLs."
            )
        )
    if kind != "base64":
        raise for_client(
            ValueError(f'Image source type {kind!r} is not supported. Send source type "base64".')
        )
    return image_block(source.get("media_type"), source.get("data"))


def _tool_result_message(block: ToolResultBlockParam, *, keep_images: bool) -> CanonicalMessage:
    return CanonicalMessage(
        role="tool",
        content=[
            ToolResultBlock(
                tool_use_id=block.tool_use_id,
                content=_tool_result_content(block, keep_images=keep_images),
                is_error=block.is_error,
            )
        ],
    )


def _message_text(msg: AnthropicMessage) -> str:
    """The concatenated text of a message, ignoring non-text blocks."""
    if isinstance(msg.content, str):
        return msg.content
    return "".join(b.text for b in msg.content if isinstance(b, TextBlockParam))


def _tool_result_content(block: ToolResultBlockParam, *, keep_images: bool) -> list[ContentBlock]:
    if block.content is None:
        return []
    if isinstance(block.content, str):
        return [TextBlock(text=block.content)]
    parts: list[ContentBlock] = []
    for part in block.content:
        if isinstance(part, TextBlockParam):
            parts.append(TextBlock(text=part.text))
        elif keep_images and _is_image(part):
            parts.append(_image_from_block(part))
        # Unknown blocks, and images outside a user turn, are dropped.
    return parts


def _tools_from_request(tools: list[AnthropicTool] | None) -> list[CanonicalTool] | None:
    if not tools:
        return None
    return [
        CanonicalTool(
            name=tool.name,
            description=tool.description or "",
            input_schema=tool.input_schema,
        )
        for tool in tools
    ]


def _tool_choice_from_request(
    choice: AnthropicToolChoice | None,
) -> CanonicalToolChoice | None:
    if choice is None:
        return None
    if choice.type == "tool":
        if not choice.name:
            raise for_client(ValueError(_TOOL_CHOICE_NAME_REQUIRED))
        return CanonicalToolChoice(mode="tool", tool_name=choice.name)
    mode = _ANTHROPIC_CHOICE_MODES[choice.type]
    return CanonicalToolChoice(mode=mode)  # type: ignore[arg-type]


def canonical_to_messages_response(
    resp: CanonicalResponse, *, response_id: str, mode: ReasoningMode = ReasoningMode.SEPARATE
) -> MessagesResponse:
    """Translate a canonical chat response to the Anthropic message shape.

    The canonical response keeps a reasoning model's thinking as blocks;
    SEPARATE reports each as a leading ``thinking`` block so clients render a
    clean answer. INLINE folds them into the answer text, for clients that never
    render thinking blocks. OFF drops them: the caller asked for no thinking.
    OFF also drops a pseudo-thinking block a model emits as plain text at the
    very start of the reply; after a thinking block it is answer text.
    """
    reasoning = thinking_parts_of(resp.content)
    answer = text_of(resp.content)
    if mode is ReasoningMode.OFF and any(isinstance(b, TextBlock) for b in resp.content[:1]):
        _, answer = split_think_tags(answer, pseudo=True)
    if mode is ReasoningMode.INLINE and reasoning:
        joined = "".join(reasoning)
        answer = f"{joined}\n\n{answer}" if answer else joined
    if mode is not ReasoningMode.SEPARATE:
        reasoning = []
    content: list[dict[str, Any]] = [{"type": "thinking", "thinking": part} for part in reasoning]
    tool_uses = [b for b in resp.content if isinstance(b, ToolUseBlock)]
    if answer or not (reasoning or tool_uses):
        content.append({"type": "text", "text": answer})
    content.extend(
        {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input} for b in tool_uses
    )
    return MessagesResponse(
        id=response_id,
        model=resp.model,
        content=content,
        stop_reason=str(resp.stop_reason),
        usage=AnthropicUsage(
            input_tokens=resp.usage.uncached_input_tokens,
            output_tokens=resp.usage.output_tokens,
            cache_read_input_tokens=resp.usage.cached_input_tokens,
        ),
    )


class _AnthropicStreamMapper:
    """Per-stream state for the canonical-to-Anthropic event converter.

    The canonical stream carries thinking and answer text in separate blocks, and
    Anthropic's wire format wants them in separate indexed blocks; the mapper
    closes the open block whenever the token kind (thinking / text / tool_use)
    changes.

    INLINE routes reasoning into the text block instead, and OFF drops it, so a
    dropped delta never opens a block. OFF also drops a reply-initial
    pseudo-thinking tag a model emits as plain text, through the same splitter
    the engine boundary uses.
    """

    def __init__(self, *, mode: ReasoningMode = ReasoningMode.SEPARATE) -> None:
        self._mode = mode
        self._pseudo: ThinkTagSplitter | None = (
            ThinkTagSplitter(pseudo=True) if mode is ReasoningMode.OFF else None
        )
        self._inline = mode is ReasoningMode.INLINE
        self._next_index = 0
        self._open: _BlockKind | None = None
        self._in_thinking = False

    def _close_open(self) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        if self._open is None:
            return []
        index = self._next_index - 1
        self._open = None
        return [
            (AnthropicEventType.CONTENT_BLOCK_STOP, {"type": "content_block_stop", "index": index})
        ]

    def _ensure_block(self, kind: _BlockKind) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        if self._open == kind:
            return []
        events = self._close_open()
        shell = (
            {"type": "thinking", "thinking": ""}
            if kind is _BlockKind.THINKING
            else {"type": "text", "text": ""}
        )
        events.append(
            (
                AnthropicEventType.CONTENT_BLOCK_START,
                {
                    "type": "content_block_start",
                    "index": self._next_index,
                    "content_block": shell,
                },
            )
        )
        self._open = kind
        self._next_index += 1
        return events

    def _delta_events(
        self, kind: _BlockKind, text: str
    ) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        if not text:
            return []
        events = self._ensure_block(kind)
        delta = (
            {"type": "thinking_delta", "thinking": text}
            if kind is _BlockKind.THINKING
            else {"type": "text_delta", "text": text}
        )
        events.append(
            (
                AnthropicEventType.CONTENT_BLOCK_DELTA,
                {"type": "content_block_delta", "index": self._next_index - 1, "delta": delta},
            )
        )
        return events

    def _answer_events(
        self, items: list[SplitItem]
    ) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        """Events for the answer text among *items*; the reasoning among them is dropped."""
        events: list[tuple[AnthropicEventType, dict[str, Any]]] = []
        for item in items:
            if isinstance(item, str):
                events.extend(self._delta_events(_BlockKind.TEXT, item))
        return events

    def block_start(
        self, event: ContentBlockStart
    ) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        if isinstance(event.block, ToolUseBlock):
            events = self._close_open()
            index = self._next_index
            self._next_index += 1
            self._open = _BlockKind.TOOL
            events.append(
                (
                    AnthropicEventType.CONTENT_BLOCK_START,
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": event.block.id,
                            "name": event.block.name,
                            "input": {},
                        },
                    },
                )
            )
            if event.block.input:
                # A provider that announces a whole call up front carries the
                # parsed input on the start block; forward it as one delta so
                # SDK accumulation still sees arguments.
                events.append(
                    (
                        AnthropicEventType.CONTENT_BLOCK_DELTA,
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(event.block.input),
                            },
                        },
                    )
                )
            return events
        # Text blocks open lazily on the first delta so an empty block never
        # emits a start/stop pair.
        self._in_thinking = isinstance(event.block, ThinkingBlock)
        return []

    def block_delta(
        self, event: ContentBlockDelta
    ) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        if isinstance(event.delta, ThinkingDelta):
            if self._mode is ReasoningMode.OFF:
                return []
            kind = _BlockKind.THINKING if self._mode is ReasoningMode.SEPARATE else _BlockKind.TEXT
            return self._delta_events(kind, event.delta.text)
        if isinstance(event.delta, TextDelta):
            if self._pseudo is None:
                return self._delta_events(_BlockKind.TEXT, event.delta.text)
            return self._answer_events(self._pseudo.feed(event.delta.text))
        if self._open is not _BlockKind.TOOL:
            # A tool delta for a block that never started is a provider quirk,
            # not a stream error; dropping beats crashing the stream.
            return []
        return [
            (
                AnthropicEventType.CONTENT_BLOCK_DELTA,
                {
                    "type": "content_block_delta",
                    "index": self._next_index - 1,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": event.delta.partial_json,
                    },
                },
            )
        ]

    def events_for(
        self, event: CanonicalStreamEvent
    ) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        """The block events one canonical event adds; a message delta closes the open block."""
        if isinstance(event, ContentBlockStart):
            return self.block_start(event)
        if isinstance(event, ContentBlockDelta):
            return self.block_delta(event)
        if isinstance(event, ContentBlockStop):
            return self.block_stop()
        if isinstance(event, MessageDelta):
            return self.close()
        return []

    def close(self) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        """Close the block still open at the end of the message."""
        return self._close_open()

    def block_stop(self) -> list[tuple[AnthropicEventType, dict[str, Any]]]:
        if self._inline and self._in_thinking:
            # INLINE shows the thinking as text: the answer continues the same block.
            self._in_thinking = False
            return []
        events = self._answer_events(self._pseudo.finish()) if self._pseudo is not None else []
        events.extend(self._close_open())
        return events


def _message_delta_event(event: MessageDelta) -> tuple[AnthropicEventType, dict[str, Any]]:
    usage = event.usage or CanonicalUsage(input_tokens=0, output_tokens=0)
    return (
        AnthropicEventType.MESSAGE_DELTA,
        {
            "type": "message_delta",
            "delta": {
                "stop_reason": str(event.stop_reason or StopReason.END_TURN),
                "stop_sequence": None,
            },
            "usage": {
                "input_tokens": usage.uncached_input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": usage.cached_input_tokens,
            },
        },
    )


async def canonical_stream_to_anthropic_events(
    events: AsyncIterator[CanonicalStreamEvent],
    *,
    model: str,
    response_id: str,
    mode: ReasoningMode = ReasoningMode.SEPARATE,
) -> AsyncIterator[tuple[AnthropicEventType, dict[str, Any]]]:
    """Turn canonical stream events into Anthropic SSE ``(type, payload)`` pairs."""
    mapper = _AnthropicStreamMapper(mode=mode)
    yield (
        AnthropicEventType.MESSAGE_START,
        {
            "type": "message_start",
            "message": {
                "id": response_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                # Anthropic puts the prompt-side counts here, but the engine
                # reports usage only in its closing chunk, so every count is
                # zeroed and the real numbers arrive with the message_delta.
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                },
            },
        },
    )
    async for event in events:
        for out in mapper.events_for(event):
            yield out
        if isinstance(event, MessageDelta):
            yield _message_delta_event(event)
        # MessageStart and MessageStop add no event. The Anthropic message_start is
        # emitted eagerly above (it needs no canonical data), and message_stop follows
        # the loop so it stays last even if the provider never sends one.
    for out in mapper.close():
        yield out
    yield (AnthropicEventType.MESSAGE_STOP, {"type": "message_stop"})
