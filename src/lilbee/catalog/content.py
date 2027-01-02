"""Content flags for catalog rows, derived from HuggingFace repo facts."""

import re
from collections.abc import Iterable

from lilbee.catalog.header_probe import SPLIT_GGUF_NAME, GgufHeader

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
_DRAFTER_GGUF_ARCH_SUFFIXES = ("-assistant", "_draft")
_HELPER_CLASS_PARTS = ("draft", "speculator", "eagle3")
_HELPER_CLASS_SUFFIX = "assistantforcausallm"
_HELPER_MODEL_TYPE_SUFFIX = "_assistant"
_HELPER_NAME_TOKEN = re.compile(r"dflash\d*|eagle3|draft|drafter|speculator", re.IGNORECASE)
_NAME_SEPARATORS = re.compile(r"[-_.]+")


def is_drafter_arch(architecture: str) -> bool:
    """True when a GGUF header's architecture is that of a drafter."""
    return architecture in _DRAFTER_GGUF_ARCHS or architecture.endswith(_DRAFTER_GGUF_ARCH_SUFFIXES)


def is_drafter_file(header: GgufHeader, filename: str) -> bool:
    """True when the header of *filename* is that of a drafter.

    A drafter names a drafter architecture, or holds fewer tensors than the layers it
    declares, so it cannot hold the model. A shard of a split file holds only a part of the
    tensors, so its count says nothing.
    """
    if is_drafter_arch(header.architecture):
        return True
    split = SPLIT_GGUF_NAME.match(filename)
    return split is None and 0 < header.tensor_count < header.block_count


def helper_refusal(ref: str) -> str:
    """The reason an installed drafter or projector takes no role."""
    return (
        f"Model '{ref}' is a helper file: it only speeds up another model or reads "
        "images for it, and cannot answer alone. Pick a full model."
    )


def is_helper_model(hf_repo: str, *, arch: str, model_type: str, classes: Iterable[str]) -> bool:
    """True for a repo that HuggingFace lists as a drafter.

    The record's architecture decides. The repo name counts only for a repo with no record.
    """
    if arch:
        return is_drafter_arch(arch)
    class_names = [name.lower() for name in classes]
    if model_type or class_names:
        return model_type.endswith(_HELPER_MODEL_TYPE_SUFFIX) or any(
            name.endswith(_HELPER_CLASS_SUFFIX) or any(part in name for part in _HELPER_CLASS_PARTS)
            for name in class_names
        )
    name = hf_repo.split("/")[-1]
    return any(_HELPER_NAME_TOKEN.fullmatch(token) for token in _NAME_SEPARATORS.split(name))
