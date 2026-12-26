"""Content flags for catalog rows, derived from HuggingFace repo facts."""

import re
from collections.abc import Callable, Iterable

# Tag stems marking a safety-stripped (abliterated/uncensored) model.
# Surveyed 2026-09-12 over 200 trending text-generation GGUF repos: uncensored
# (38) and abliterated (28) dominate; decensored, nsfw, and heretic cover the
# rest of the tag vocabulary, each a singleton-class tag in the sample.
STRIPPED_TAG_STEMS: tuple[str, ...] = ("uncensor", "abliter", "decensor", "nsfw", "heretic")


def is_safety_stripped(tags: Iterable[str]) -> bool:
    """True when any tag names safety-stripped content (case-insensitive)."""
    return any(stem in tag.lower() for tag in tags for stem in STRIPPED_TAG_STEMS)


# A speculative-decoding helper (a drafter) drafts tokens for another model and cannot answer alone.
_DRAFTER_GGUF_ARCHS = frozenset({"dflash", "dflash-draft", "eagle3", "gemma4_mtp"})
_DRAFTER_GGUF_ARCH_SUFFIX = "-assistant"
_HELPER_CLASS_PARTS = ("draft", "speculator", "eagle3")
_HELPER_CLASS_SUFFIX = "assistantforcausallm"
_HELPER_MODEL_TYPE_SUFFIX = "_assistant"
_HELPER_NAME_TOKEN = re.compile(r"dflash\d*|eagle3|draft|drafter|speculator", re.IGNORECASE)
_NAME_SEPARATORS = re.compile(r"[-_.]+")


def is_drafter_arch(architecture: str) -> bool:
    """True when a GGUF header's architecture is that of a drafter."""
    return architecture in _DRAFTER_GGUF_ARCHS or architecture.endswith(_DRAFTER_GGUF_ARCH_SUFFIX)


def drafter_refusal(ref: str) -> str:
    """The reason an installed drafter takes no role."""
    return (
        f"Model '{ref}' is a drafter: it only speeds up another model and cannot "
        "answer alone. Pick a full model."
    )


def is_helper_model(
    hf_repo: str,
    *,
    arch: str,
    model_type: str,
    classes: Iterable[str],
    weights_arch: Callable[[], str],
) -> bool:
    """True for a repo that holds only a drafter.

    The record's architecture decides. A drafter architecture counts only when
    *weights_arch*, the header of the largest model file, is a drafter too. The
    repo name counts only for a repo with no record.
    """
    if arch:
        return is_drafter_arch(arch) and is_drafter_arch(weights_arch())
    class_names = [name.lower() for name in classes]
    if model_type or class_names:
        return model_type.endswith(_HELPER_MODEL_TYPE_SUFFIX) or any(
            name.endswith(_HELPER_CLASS_SUFFIX) or any(part in name for part in _HELPER_CLASS_PARTS)
            for name in class_names
        )
    name = hf_repo.split("/")[-1]
    return any(_HELPER_NAME_TOKEN.fullmatch(token) for token in _NAME_SEPARATORS.split(name))
