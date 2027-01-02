"""Domain enums for model task and source classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from lilbee._hub_load import hub_load
from lilbee.core.client_text import ClientChoice, ClientFacing, for_client


class ModelTask(ClientChoice):
    """Task classification for models."""

    CHAT = "chat"
    EMBEDDING = "embedding"
    VISION = "vision"
    RERANK = "rerank"


class ModelFormat(StrEnum):
    """A weight file format an engine loads."""

    GGUF = "gguf"
    MLX = "mlx"
    OPENVINO = "openvino"
    SAFETENSORS = "safetensors"
    XDNA = "xdna"


class ModelSource(ClientChoice):
    """Where a model is stored.

    StrEnum (not Enum) so ``ModelSource.NATIVE == "native"`` is True at
    runtime. Pre-existing tests, JSON-decoded payloads from older clients,
    and server handler comparisons against bare strings keep working
    without an explicit ``.value`` lookup or enum import.
    """

    NATIVE = "native"  # lilbee's GGUF files in cfg.models_dir
    REMOTE = "remote"  # Models managed by a remote SDK-backed service
    FRONTIER = "frontier"  # Cloud API-key models (Gemini/OpenAI/Anthropic/…)
    OLLAMA = "ollama"  # Models served by a reachable Ollama endpoint
    LM_STUDIO = "lm_studio"  # Models served by a reachable LM Studio endpoint

    @classmethod
    def parse(cls, value: str | None) -> ModelSource | None:
        """Parse a user-supplied source string. Empty or None means 'all'.

        Raises ValueError on any other non-empty input so callers get a
        consistent error type regardless of entry point (CLI, MCP, server).
        """
        if value is None or value == "":
            return None
        try:
            return cls(value)
        except ValueError as exc:
            valid = ", ".join(s.value for s in cls)
            raise for_client(
                ValueError(f"invalid source {value!r}; expected one of: {valid}")
            ) from exc


class KeyStatus(StrEnum):
    """Whether a hosted provider's API key is configured and accepted."""

    READY = "ready"
    MISSING_KEY = "missing_key"
    INVALID_KEY = "invalid_key"


class CatalogSize(ClientChoice):
    """Size bucket for catalog filtering, keyed on parameter count.

    Not named ``FRONTIER`` at the top end: ``CatalogRowKind.FRONTIER`` already
    means cloud API-key models, the opposite side of the local/remote split.
    """

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    HUGE = "huge"


class CatalogSort(ClientChoice):
    """Sort key for catalog browse results."""

    FEATURED = "featured"
    DOWNLOADS = "downloads"
    NAME = "name"
    SIZE_ASC = "size_asc"
    SIZE_DESC = "size_desc"


def status_can_pass(status: int) -> bool:
    """True for an HTTP error status that a later request can get past."""
    later = (HTTPStatus.REQUEST_TIMEOUT, HTTPStatus.TOO_MANY_REQUESTS)
    return status in later or status >= HTTPStatus.INTERNAL_SERVER_ERROR


class ReadFailure(StrEnum):
    """Why a HuggingFace listing read gave no page."""

    UNREACHABLE = "unreachable"
    REFUSED = "refused"
    BAD_SETTING = "bad_setting"


READ_FAILURE_TEXT = {
    ReadFailure.UNREACHABLE: "HuggingFace could not be reached. Check the network and try again.",
    ReadFailure.REFUSED: "HuggingFace refused the request. Wait, then try again.",
}


def read_failure_text(failure: ReadFailure) -> str:
    """The sentence every surface shows for *failure*."""
    if failure is ReadFailure.BAD_SETTING:
        return hub_load.refusal
    return READ_FAILURE_TEXT[failure]


class HubReadError(ClientFacing, RuntimeError):
    """A catalog page has no rows because the HuggingFace read failed."""


class ModelCompat(StrEnum):
    """Whether an engine that can run here lists a model's architecture."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


class ArchKey(StrEnum):
    """The identifier of a model that an engine's architecture set names."""

    GGUF = "gguf"  # ``general.architecture`` of a GGUF header
    MODEL_TYPE = "model_type"  # ``model_type`` of ``config.json``
    CLASSES = "classes"  # ``architectures`` of ``config.json``


@dataclass(frozen=True)
class ArchSet:
    """The architectures one engine lists, and the identifier that names them."""

    key: ArchKey
    names: frozenset[str]


@dataclass(frozen=True)
class DeclaredArch:
    """What a model says its architecture is; a field is empty when the model states none."""

    format: ModelFormat = ModelFormat.GGUF
    gguf: str = ""
    model_type: str = ""
    classes: tuple[str, ...] = ()

    def names(self, key: ArchKey) -> frozenset[str]:
        """The stated identifiers of *key*."""
        stated = {
            ArchKey.GGUF: (self.gguf,),
            ArchKey.MODEL_TYPE: (self.model_type,),
            ArchKey.CLASSES: self.classes,
        }[key]
        return frozenset(name for name in stated if name)

    @property
    def stated(self) -> bool:
        """True when the model states an identifier that its format carries."""
        if self.format is ModelFormat.GGUF:
            return bool(self.gguf)
        return bool(self.model_type or self.classes)

    @property
    def label(self) -> str:
        """The name a message shows: the GGUF architecture, else the class, else the type."""
        if self.format is ModelFormat.GGUF:
            return self.gguf
        return next((name for name in (*self.classes, self.model_type) if name), "")


class DescriptionState(StrEnum):
    """What a read of a model's description gave."""

    AVAILABLE = "available"
    NONE = "none"
    OFFLINE = "offline"
    ACCOUNT_NEEDED = "account_needed"
    TOO_SLOW = "too_slow"


class LoadAnswer(StrEnum):
    """Whether the engine loads one model file."""

    ACCEPTED = "accepted"
    REFUSED = "refused"
    NO_ANSWER = "no_answer"
