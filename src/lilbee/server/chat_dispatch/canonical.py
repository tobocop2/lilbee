"""Protocol-neutral chat request, response, stream-event, and token-count types."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Literal

from lilbee.core.client_text import for_client


class StopReason(StrEnum):
    """Why a canonical chat response ended."""

    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    TOOL_USE = "tool_use"


@dataclass(frozen=True)
class TextBlock:
    """Plain-text content block."""

    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ThinkingBlock:
    """One block of the model's reasoning, kept apart from the answer text."""

    thinking: str
    type: Literal["thinking"] = "thinking"


@dataclass(frozen=True)
class ToolUseBlock:
    """Assistant-emitted tool invocation with parsed JSON arguments."""

    id: str
    name: str
    input: dict[str, Any]
    type: Literal["tool_use"] = "tool_use"


@dataclass(frozen=True)
class ToolResultBlock:
    """Caller-supplied tool result paired to a prior ToolUseBlock by id."""

    tool_use_id: str
    content: list[ContentBlock]
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


class ImageMediaType(StrEnum):
    """Image media types a chat request may carry."""

    PNG = "image/png"
    JPEG = "image/jpeg"
    GIF = "image/gif"
    WEBP = "image/webp"


@dataclass(frozen=True)
class ImageBlock:
    """Base64 image in a user turn or a tool result."""

    media_type: ImageMediaType
    data: str
    type: Literal["image"] = "image"


ContentBlock = TextBlock | ThinkingBlock | ToolUseBlock | ToolResultBlock | ImageBlock


def image_block(media_type: str | None, data: str | None) -> ImageBlock:
    """Build an :class:`ImageBlock`, or raise ``ValueError`` naming what is wrong with the image."""
    try:
        kind = ImageMediaType(media_type or "")
    except ValueError:
        accepted = ", ".join(m.value for m in ImageMediaType)
        raise for_client(
            ValueError(
                f"Image media type {media_type!r} is not supported. Send one of: {accepted}."
            )
        ) from None
    if not data:
        raise for_client(ValueError("The image holds no data. Send the image as base64."))
    try:
        base64.b64decode(data, validate=True)
    except ValueError:
        raise for_client(ValueError("The image data is not valid base64.")) from None
    return ImageBlock(media_type=kind, data=data)


@dataclass(frozen=True)
class CanonicalMessage:
    """One chat turn; content is always a typed-block list."""

    role: Literal["user", "assistant", "tool"]
    content: list[ContentBlock]

    @classmethod
    def from_string(
        cls,
        *,
        role: Literal["user", "assistant", "tool"],
        text: str,
    ) -> CanonicalMessage:
        """Build a single-text-block message from a raw string."""
        return cls(role=role, content=[TextBlock(text=text)])


@dataclass(frozen=True)
class CanonicalTool:
    """Tool definition (JSON-Schema input shape)."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class CanonicalToolChoice:
    """Tool-choice mode; ``tool_name`` is required only when ``mode == "tool"``."""

    mode: Literal["auto", "any", "none", "tool"]
    tool_name: str | None = None

    def __post_init__(self) -> None:
        # Without this the None reaches the provider as
        # {"function": {"name": None}}, a malformed tool choice rather than a
        # rejected request.
        if self.mode == "tool" and not self.tool_name:
            raise for_client(ValueError('CanonicalToolChoice(mode="tool") requires a tool_name'))


@dataclass(frozen=True)
class CanonicalChatRequest:
    """Canonical chat request consumed by the dispatch layer."""

    model: str
    messages: list[CanonicalMessage]
    system: str | None = None
    tools: list[CanonicalTool] | None = None
    tool_choice: CanonicalToolChoice | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repeat_penalty: float | None = None
    max_tokens: int | None = None
    seed: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: list[str] | None = None
    stream: bool = False
    # Thinking-template control (chat_template_kwargs.enable_thinking); None
    # leaves the model's template default in place.
    think: bool | None = None
    # The thinking budget the request asks for, in tokens.
    reasoning_budget_tokens: int | None = None
    # The caller's response_format, forwarded to the engine as sent.
    response_format: Any = None
    # Image parts the request carried that the model does not read: images outside a
    # user turn (tool results of other turns included), and every image sent to a
    # model with no vision projector.
    dropped_images: int = 0
    # False for a request that names no model: ``model`` holds the configured chat model
    # for the checks, and the provider answers with the chat model it serves.
    names_model: bool = True


# Tells the client how many image parts the server dropped from its request.
IMAGES_DROPPED_HEADER = "X-Lilbee-Images-Dropped"


IMAGES_DROPPED_REASON_HEADER = "X-Lilbee-Images-Dropped-Reason"

IMAGES_DROPPED_REASON = (
    "The served chat model has no vision projector, so it does not read images. "
    "Use a chat model that has a vision projector."
)

IMAGES_ONLY_MESSAGE = (
    f"The request holds only image content. {IMAGES_DROPPED_REASON} Send text with the request."
)


def images_dropped_headers(req: CanonicalChatRequest) -> dict[str, str]:
    """The header that counts the images dropped from *req*."""
    return {IMAGES_DROPPED_HEADER: str(req.dropped_images)}


def images_dropped_response_headers(req: CanonicalChatRequest) -> dict[str, str]:
    """Response headers that give the count and the reason for the images dropped from *req*."""
    if not req.dropped_images:
        return {}
    return {**images_dropped_headers(req), IMAGES_DROPPED_REASON_HEADER: IMAGES_DROPPED_REASON}


def text_of(blocks: list[ContentBlock]) -> str:
    """The answer text of *blocks*: every text block joined, thinking and tool blocks left out."""
    return "".join(b.text for b in blocks if isinstance(b, TextBlock))


def thinking_parts_of(blocks: list[ContentBlock]) -> list[str]:
    """The reasoning of *blocks*, one entry per thinking block, in order."""
    return [b.thinking for b in blocks if isinstance(b, ThinkingBlock)]


def _blocks_carry_content(blocks: list[ContentBlock]) -> bool:
    for block in blocks:
        if isinstance(block, TextBlock) and block.text:
            return True
        if isinstance(block, (ToolUseBlock, ImageBlock)):
            return True
        if isinstance(block, ToolResultBlock) and _blocks_carry_content(block.content):
            return True
    return False


def require_content_beside_images(req: CanonicalChatRequest) -> CanonicalChatRequest:
    """Return *req*, or raise ``ValueError`` when dropping its images left nothing to read."""
    if req.dropped_images and not req.system:
        carries_content = any(_blocks_carry_content(m.content) for m in req.messages)
        if not carries_content:
            raise for_client(ValueError(IMAGES_ONLY_MESSAGE))
    return req


def iter_images(blocks: list[ContentBlock]) -> Iterator[ImageBlock]:
    """The image blocks of *blocks* in order, including those inside tool results."""
    for block in blocks:
        if isinstance(block, ImageBlock):
            yield block
        elif isinstance(block, ToolResultBlock):
            yield from iter_images(block.content)


def has_images(req: CanonicalChatRequest) -> bool:
    """Whether any message of *req* holds an image block, in a tool result or not."""
    return any(next(iter_images(m.content), None) is not None for m in req.messages)


def _without_images(blocks: list[ContentBlock]) -> tuple[list[ContentBlock], int]:
    """*blocks* with every image removed, and how many were removed."""
    kept: list[ContentBlock] = []
    removed = 0
    for block in blocks:
        if isinstance(block, ImageBlock):
            removed += 1
        elif isinstance(block, ToolResultBlock):
            inner, count = _without_images(block.content)
            kept.append(replace(block, content=inner))
            removed += count
        else:
            kept.append(block)
    return kept, removed


def strip_images(req: CanonicalChatRequest) -> CanonicalChatRequest:
    """Return *req* without its image blocks, counting them in ``dropped_images``.

    A turn that held only images stays, empty, so the turns keep alternating.
    """
    messages: list[CanonicalMessage] = []
    removed = 0
    for msg in req.messages:
        kept, count = _without_images(msg.content)
        removed += count
        messages.append(replace(msg, content=kept))
    return replace(req, messages=messages, dropped_images=req.dropped_images + removed)


@dataclass(frozen=True)
class CanonicalUsage:
    """Token-count summary for one chat response."""

    input_tokens: int
    output_tokens: int
    # Prompt tokens served from the engine's cache, a subset of input_tokens.
    cached_input_tokens: int = 0
    # Output tokens the engine spent on reasoning, a subset of output_tokens.
    reasoning_tokens: int = 0

    @property
    def uncached_input_tokens(self) -> int:
        """Prompt tokens the engine did not serve from its cache."""
        return self.input_tokens - self.cached_input_tokens


class TokenCountAccuracy(StrEnum):
    """Whether a prompt token count was measured on the backend or estimated."""

    EXACT = "exact"
    ESTIMATED = "estimated"


@dataclass(frozen=True)
class PromptTokenCount:
    """Tokens a prompt costs, and how the number was arrived at."""

    tokens: int
    accuracy: TokenCountAccuracy


@dataclass(frozen=True)
class CanonicalResponse:
    """Canonical non-streaming chat response."""

    id: str
    model: str
    content: list[ContentBlock]
    stop_reason: StopReason
    usage: CanonicalUsage


@dataclass(frozen=True)
class MessageStart:
    """Stream prelude carrying the message id and model ref."""

    id: str
    model: str


@dataclass(frozen=True)
class ContentBlockStart:
    """Opens a fresh content block at ``index`` with an initial shell."""

    index: int
    block: ContentBlock


@dataclass(frozen=True)
class TextDelta:
    """One text-token delta within an open text block."""

    text: str


@dataclass(frozen=True)
class ThinkingDelta:
    """One reasoning delta within an open thinking block."""

    text: str


@dataclass(frozen=True)
class ToolUseDelta:
    """Accumulating JSON fragment within an open tool-use block."""

    partial_json: str


@dataclass(frozen=True)
class ContentBlockDelta:
    """Delta payload routed to the content block at ``index``."""

    index: int
    delta: TextDelta | ThinkingDelta | ToolUseDelta


@dataclass(frozen=True)
class ContentBlockStop:
    """Closes the content block at ``index``."""

    index: int


@dataclass(frozen=True)
class MessageDelta:
    """Trailing metadata; either field may carry a value, never both required."""

    stop_reason: StopReason | None = None
    usage: CanonicalUsage | None = None


@dataclass(frozen=True)
class MessageStop:
    """Stream terminator."""


CanonicalStreamEvent = (
    MessageStart
    | ContentBlockStart
    | ContentBlockDelta
    | ContentBlockStop
    | MessageDelta
    | MessageStop
)
