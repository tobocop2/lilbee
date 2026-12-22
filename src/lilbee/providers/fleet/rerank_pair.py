"""The token layout a cross-encoder reads: ``head query middle document tail``.

llama-server builds the pair itself from three flags. The launch sets them to this
layout, and the client cuts the two texts to the room that the special tokens leave.

The special tokens follow llama.cpp's own pair rule (``format_prompt_rerank``):
BOS when ``add_bos_token``; EOS then SEP between the texts when ``add_eos_token``
and ``add_sep_token``; EOS at the end when ``add_eos_token``. The converter
writes the three flags from the model's Hugging Face pair template. A GGUF from
before the converter wrote ``add_sep_token`` has no such key; the absent flag
then takes the value of the Hugging Face pair processor for the vocabulary: Bert
processing (one separator) for WordPiece, Roberta processing (two) for any other.

A GGUF with a rerank template is the exception: llama-server puts the two texts into
the template and adds no special tokens, so the template takes the room instead.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# The tokenizer.ggml.model value of a WordPiece vocabulary.
_WORDPIECE = "bert"
# The places of the two texts in a rerank template.
_TEMPLATE_PLACEHOLDERS = ("{query}", "{document}")


@dataclass(frozen=True)
class RerankPair:
    """What a reranker reads around the query and the document of one pair."""

    head: tuple[int, ...]
    middle: tuple[int, ...]
    tail: tuple[int, ...]
    template: str | None = None

    def frame_tokens(self, count_tokens: Callable[[str], int]) -> int:
        """The tokens of a pair beside its two texts; *count_tokens* counts a template's text."""
        if self.template is None:
            return len(self.head) + len(self.middle) + len(self.tail)
        frame = self.template
        for placeholder in _TEMPLATE_PLACEHOLDERS:
            frame = frame.replace(placeholder, "")
        return count_tokens(frame)

    def overrides(self) -> tuple[str, ...]:
        """llama-server arguments that make the server's pair layout equal this one."""
        flags = {
            "add_bos_token": bool(self.head),
            "add_eos_token": bool(self.tail),
            "add_sep_token": len(self.middle) > len(self.tail),
        }
        return tuple(
            arg
            for key, value in flags.items()
            for arg in ("--override-kv", f"tokenizer.ggml.{key}=bool:{str(value).lower()}")
        )

    def to_state(self) -> dict[str, Any]:
        """JSON-safe form for the engine state file."""
        return {
            "head": list(self.head),
            "middle": list(self.middle),
            "tail": list(self.tail),
            "template": self.template,
        }

    @classmethod
    def from_state(cls, payload: Mapping[str, Any]) -> RerankPair:
        """Rebuild a pair layout from :meth:`to_state` output; an absent template is None."""
        return cls(
            head=tuple(int(i) for i in payload["head"]),
            middle=tuple(int(i) for i in payload["middle"]),
            tail=tuple(int(i) for i in payload["tail"]),
            template=payload.get("template"),
        )


def cut_longest_first(
    first: Sequence[int], second: Sequence[int], room: int | None
) -> tuple[Sequence[int], Sequence[int]]:
    """Cut two texts to *room* tokens together, as Hugging Face ``longest_first`` does.

    A *room* of None cuts nothing.
    If the shorter text fits in half the room, only the longer text is cut.
    Otherwise each text keeps half, and the longer one keeps the odd token.
    """
    if room is None or len(first) + len(second) <= room:
        return first, second
    room = max(room, 0)
    short, long = sorted((len(first), len(second)))
    long = short if short > room else max(short, room - short)
    if short + long > room:
        short = room // 2
        long = short + room % 2
    if len(first) > len(second):
        return first[:long], second[:short]
    return first[:short], second[:long]


def rerank_pair_from_meta(meta: Mapping[str, str] | None) -> RerankPair | None:
    """The pair layout from a reranker GGUF's tokenizer facts, or None when they are missing."""
    if not meta:
        return None
    bos = _token_id(meta, "bos_token_id")
    sep = _token_id(meta, "sep_token_id")
    eos = _token_id(meta, "eos_token_id")
    # llama.cpp ends a text with SEP when the file names no EOS; the converter
    # names EOS as SEP when the tokenizer has no SEP of its own.
    eos = sep if eos is None else eos
    if bos is None or eos is None:
        return None
    sep = eos if sep is None else sep
    add_bos = _flag(meta, "add_bos_token", default=True)
    add_eos = _flag(meta, "add_eos_token", default=True)
    add_sep = _flag(meta, "add_sep_token", default=meta.get("tokenizer_model") != _WORDPIECE)
    ends = (eos,) if add_eos else ()
    return RerankPair(
        head=(bos,) if add_bos else (),
        middle=(*ends, sep) if add_sep else ends,
        tail=ends,
        template=meta.get("rerank_template"),
    )


def _token_id(meta: Mapping[str, str], key: str) -> int | None:
    """The token id stored under *key*, or None when the file has none."""
    raw = meta.get(key)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _flag(meta: Mapping[str, str], key: str, *, default: bool) -> bool:
    """The boolean stored under *key*, or *default* when the file has none."""
    raw = meta.get(key)
    if raw is None:
        return default
    return raw.strip().lower() == "true"
