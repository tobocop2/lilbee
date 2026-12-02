"""Splits ``<think>`` tags out of engine content into reasoning parts, at the engine boundary."""

from __future__ import annotations

from lilbee.providers.base import THINK_CLOSE_TAG, THINK_OPEN_TAG, ReasoningDelta

PSEUDO_THINKING_TAGS = ("anthropic_thinking", "anti_codeblock", "thinking")
"""Tag names some models emit as literal reply-initial planning blocks in plain text."""

SplitItem = str | ReasoningDelta


class ThinkTagSplitter:
    """Splits a content stream into answer text and :class:`ReasoningDelta` parts.

    Stateful because a tag can arrive split across deltas. Whitespace right after
    a closing tag is dropped. With *pseudo*, a reply-initial planning tag from
    ``PSEUDO_THINKING_TAGS`` opens a reasoning block as well; once the reply
    starts with anything else, text passes through verbatim.
    """

    def __init__(self, *, pseudo: bool = False) -> None:
        self._buf = ""
        self._in_think = False
        self._close_tag = THINK_CLOSE_TAG
        self._skip_space = False
        self._deciding = pseudo

    def feed(self, text: str) -> list[SplitItem]:
        """Take a content delta and return the answer text and reasoning it completes."""
        self._buf += text
        out: list[SplitItem] = []
        while self._buf:
            piece = self._take_reasoning() if self._in_think else self._take_text()
            if piece is None:
                break
            if isinstance(piece, ReasoningDelta):
                if piece.text:
                    out.append(piece)
            elif piece:
                out.append(piece)
        return out

    def feed_fields(self, reasoning: str, content: str) -> list[SplitItem]:
        """Take one engine delta: its separate reasoning field first, then its content.

        Whitespace between the engine's reasoning and the answer is dropped, as
        it is after a closing tag.
        """
        out: list[SplitItem] = []
        if reasoning:
            out.append(ReasoningDelta(reasoning))
            self._skip_space = True
        out.extend(self.feed(content))
        return out

    def finish(self) -> list[SplitItem]:
        """Release what the splitter still holds at the end of the content."""
        rest, self._buf = self._buf, ""
        in_think, self._in_think = self._in_think, False
        self._deciding = False
        if not rest:
            return []
        return [ReasoningDelta(rest) if in_think else rest]

    def _take_reasoning(self) -> SplitItem | None:
        close_idx = self._buf.find(self._close_tag)
        if close_idx == -1:
            if _could_be_partial(self._close_tag, self._buf):
                return None
            text, self._buf = self._buf, ""
            return ReasoningDelta(text)
        text = self._buf[:close_idx]
        self._buf = self._buf[close_idx + len(self._close_tag) :]
        self._in_think = False
        self._close_tag = THINK_CLOSE_TAG
        self._skip_space = True
        return ReasoningDelta(text)

    def _take_text(self) -> SplitItem | None:
        if self._skip_space:
            self._buf = self._buf.lstrip()
            if not self._buf:
                return None
            self._skip_space = False
        if self._deciding and not self._decide_initial():
            return None
        if self._in_think:
            return ""
        open_idx = self._buf.find(THINK_OPEN_TAG)
        if open_idx == -1:
            if _could_be_partial(THINK_OPEN_TAG, self._buf):
                return None
            text, self._buf = self._buf, ""
            return text
        before = self._buf[:open_idx]
        self._buf = self._buf[open_idx + len(THINK_OPEN_TAG) :]
        self._in_think = True
        return before

    def _decide_initial(self) -> bool:
        """Decide whether the reply opens with a pseudo tag; False while undecidable."""
        stripped = self._buf.lstrip()
        for name in PSEUDO_THINKING_TAGS:
            open_tag = f"<{name}>"
            if stripped.startswith(open_tag):
                self._deciding = False
                self._in_think = True
                self._close_tag = f"</{name}>"
                self._buf = stripped[len(open_tag) :]
                return True
        if any(f"<{name}>".startswith(stripped) for name in PSEUDO_THINKING_TAGS):
            return False
        self._deciding = False
        return True


def split_think_tags(text: str, *, pseudo: bool = False) -> tuple[tuple[str, ...], str]:
    """Split a whole reply into its reasoning blocks and its answer text.

    Each reasoning block is one part, in order, with its outer whitespace
    removed. An unterminated block holds everything after its tag: the model
    never reached an answer.
    """
    splitter = ThinkTagSplitter(pseudo=pseudo)
    blocks: list[str] = []
    answer: list[str] = []
    in_block = False
    for item in [*splitter.feed(text), *splitter.finish()]:
        if isinstance(item, ReasoningDelta):
            if in_block:
                blocks[-1] += item.text
            else:
                blocks.append(item.text)
            in_block = True
        else:
            answer.append(item)
            in_block = False
    stripped = (block.strip() for block in blocks)
    return tuple(block for block in stripped if block), "".join(answer)


def message_parts(extracted: str, content: str) -> tuple[tuple[str, ...], str]:
    """A whole reply's reasoning parts and answer text.

    *extracted* is the reasoning the engine reported in its own field. It is the
    first part, and the whitespace between it and the answer is dropped. Any
    ``<think>`` block the engine left in *content* adds one part.
    """
    inline_parts, answer = split_think_tags(content)
    own = extracted.strip()
    if extracted:
        answer = answer.lstrip()
    return ((own,) if own else ()) + inline_parts, answer


def _could_be_partial(tag: str, buf: str) -> bool:
    """Whether the end of *buf* could be the start of *tag*."""
    return any(buf.endswith(tag[:length]) for length in range(1, len(tag)))
