"""Protocol-neutral chat request, response, stream-event, and token-count types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal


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


ContentBlock = TextBlock | ThinkingBlock | ToolUseBlock | ToolResultBlock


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
            raise ValueError('CanonicalToolChoice(mode="tool") requires a tool_name')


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
    max_tokens: int | None = None
    seed: int | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    stop: list[str] | None = None
    stream: bool = False
    # Thinking-template control (chat_template_kwargs.enable_thinking); None
    # leaves the model's template default in place.
    think: bool | None = None
    # Tokens the caller allows for reasoning; it tightens the configured limit, never loosens it.
    reasoning_budget_tokens: int | None = None
    # The caller's response_format, forwarded to the engine as sent.
    response_format: Any = None
    # Image parts the wire request carried and the translator dropped.
    dropped_images: int = 0


# Tells the client how many image parts the server dropped from its request.
IMAGES_DROPPED_HEADER = "X-Lilbee-Images-Dropped"


IMAGES_DROPPED_REASON_HEADER = "X-Lilbee-Images-Dropped-Reason"

IMAGES_DROPPED_REASON = (
    "Chat does not load the vision projector, so it drops images. "
    "Use the vision role to read images."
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
        if isinstance(block, ToolUseBlock):
            return True
        if isinstance(block, ToolResultBlock) and _blocks_carry_content(block.content):
            return True
    return False


def require_content_beside_images(req: CanonicalChatRequest) -> CanonicalChatRequest:
    """Return *req*, or raise ``ValueError`` when dropping its images left nothing to read."""
    if req.dropped_images and not req.system:
        carries_content = any(_blocks_carry_content(m.content) for m in req.messages)
        if not carries_content:
            raise ValueError(IMAGES_ONLY_MESSAGE)
    return req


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
