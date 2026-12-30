"""Messages that tell a person what to do, with that step typed so each surface can word it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Self


class Step(StrEnum):
    """What a message asks a person to do."""

    ADD_DOCUMENTS = "add_documents"
    ANALYZE = "analyze"
    ANALYZE_OFF = "analyze_off"
    CHOOSE_MODEL = "choose_model"
    CLEAR_PLACEMENT = "clear_placement"
    DOWNLOAD_AGAIN = "download_again"
    DOWNLOAD_IT = "download_it"
    DOWNLOAD_WEIGHTS = "download_weights"
    ENGINE = "engine"
    INSTALL_FIRST_MODEL = "install_first_model"
    INSTALL_FROM_CATALOG = "install_from_catalog"
    DOWNLOAD_GGUF = "download_gguf"
    LOGIN = "login"
    PICK_EMBEDDING_MODEL = "pick_embedding_model"
    PICK_MODEL = "pick_model"
    REBUILD = "rebuild"
    REMOVE_AND_DOWNLOAD = "remove_and_download"
    REMOVE_MODEL = "remove_model"
    SETUP_CRAWLER = "setup_crawler"
    STATUS = "status"
    STOP_ENGINE = "stop_engine"
    SYNC = "sync"
    USE_ROLE_MODEL = "use_role_model"
    WIKI_BUILD = "wiki_build"


@dataclass(frozen=True)
class Remedy:
    """The part of a message that names a step: *shared* is what the command line says.

    *values* fill the placeholders of another surface's words for *step*.
    """

    step: Step
    shared: str
    values: Mapping[str, str]


class Worded(str):
    """Text lilbee wrote that keeps its remedies, so a surface can word them again.

    The string itself is the shared wording. ``+`` keeps the remedies; an f-string,
    ``format`` or ``join`` gives plain shared text (see ``client_text.joined``).
    """

    parts: tuple[str | Remedy, ...]

    def __new__(cls, *parts: str | Remedy) -> Self:
        flat: list[str | Remedy] = []
        for part in parts:
            flat.extend(part.parts if isinstance(part, Worded) else (part,))
        text = "".join(part.shared if isinstance(part, Remedy) else part for part in flat)
        worded = super().__new__(cls, text)
        worded.parts = tuple(flat)
        return worded

    def __str__(self) -> str:
        return self

    def __add__(self, other: str) -> Worded:
        return Worded(self, other)

    def __radd__(self, other: str) -> Worded:
        return Worded(other, self)

    def rstrip(self, chars: str | None = None, /) -> Worded:
        """``str.rstrip`` that keeps each remedy before the cut."""
        parts = list(self.parts)
        while parts:
            last = parts.pop()
            # A part is plain text or a remedy, and each holds its text in its own place.
            if isinstance(last, Remedy):
                shared = last.shared.rstrip(chars)
                if shared:
                    return Worded(*parts, Remedy(last.step, shared, last.values))
            elif cut := last.rstrip(chars):
                return Worded(*parts, cut)
        return Worded()

    def wording(self, words: Mapping[Step, str]) -> str:
        """The text with each remedy in *words*; no other part changes."""
        return "".join(
            words[part.step].format(**part.values) if isinstance(part, Remedy) else part
            for part in self.parts
        )


def remedy(step: Step, shared: str, **values: str) -> Worded:
    """A remedy as a message of its own, ready to be joined to other text with ``+``."""
    return Worded(Remedy(step, shared, values))


def engine_command(command: str, *, quote: str = "") -> Worded:
    """The remedy that runs ``lilbee engine`` *command*, between *quote* marks."""
    return remedy(Step.ENGINE, f"{quote}lilbee engine {command}{quote}", command=command)


def with_remedies(source: str, changed: str) -> str:
    """*changed*, a new form of *source*, with each remedy whose words it holds once."""
    if source == changed:
        return source
    # A text with no remedy is a plain string.
    if not isinstance(source, Worded):
        return changed
    parts: list[str | Remedy] = []
    rest = changed
    for part in source.parts:
        # A part is plain text or a remedy.
        if isinstance(part, Remedy) and rest.count(part.shared) == 1:
            before, _, rest = rest.partition(part.shared)
            parts += [before, part]
    return Worded(*parts, rest) if parts else changed
