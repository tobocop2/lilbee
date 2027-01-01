"""Model reference parsing and option translation.

Single source of truth for classifying model strings and translating
generation options per provider type. This module must NOT import from
lilbee.config or lilbee.models to avoid circular imports.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from lilbee.catalog.refs import (
    canonical_ref,
    is_gguf_filename,
    is_native_gguf_shape,
    matching_ref,
    model_format,
)
from lilbee.catalog.types import ModelFormat, ModelSource
from lilbee.core.client_text import for_client
from lilbee.providers.base import (
    REASONING_OPTION,
    ChosenSeed,
    ProviderError,
    ProviderErrorKind,
    filter_options,
    normalize_generation_options,
)
from lilbee.providers.local_servers import local_server_for_key, local_server_for_label
from lilbee.providers.server_registry import (
    API_PROVIDERS,
    BUILTIN_PREFIXES,
    LOCAL_PROVIDER,
    route_for,
)

OLLAMA_NO_THINKING = "none"


def _is_windows_path(raw: str) -> bool:
    """True when *raw* is an absolute Windows path, on every host.

    ``PureWindowsPath`` reads Windows roots on a POSIX host too. It keeps a
    drive-relative ``C:models\\x.gguf`` out: the fleet cannot load it.
    """
    return PureWindowsPath(raw).is_absolute()


def is_native_gguf_ref(raw: str) -> bool:
    """True when *raw* is a GGUF with the ``<org>/<repo>/<file>.gguf`` shape or an absolute path.

    An absolute Windows path can carry no forward slash, so ``C:\\models\\x.gguf``
    classifies like ``/models/x.gguf``.

    The suffix check is case-sensitive on purpose: repo extraction
    (:func:`lilbee.catalog.refs.hf_repo_from_ref`) only recognises the
    lowercase ``.gguf`` suffix, and classification must agree with it.
    """
    return is_native_gguf_shape(raw) or (is_gguf_filename(raw) and _is_windows_path(raw))


def is_loose_model_file(raw: str) -> bool:
    """True when *raw* is an absolute path to an existing file, loadable without a manifest.

    A directory answers False. It exists, but the engine cannot load it, and
    every caller here treats a True as "this ref serves as it stands".
    """
    candidate = Path(raw)
    return candidate.is_absolute() and candidate.is_file()


def routes_to_native_gguf(raw: str) -> bool:
    """True when *raw* is a native GGUF shape not claimed by a local-server prefix.

    Local-server prefixes (``ollama/``, ``lm_studio/``) are exempt from the
    shape rule: those servers report model ids that can themselves look like
    GGUF paths, so the prefix wins over the shape.
    """
    return not _has_local_server_prefix(raw) and is_native_gguf_ref(raw)


def routes_to_native_model(raw: str, *, read_presets: bool = False) -> bool:
    """True when *raw* is a native model in any format.

    A GGUF shape follows :func:`routes_to_native_gguf`. A ``#<format>`` ref
    routes natively unless its prefix names a provider: ``openai/x#mlx`` and
    ``ollama/x#mlx`` keep their provider. A malformed format qualifier is not a
    native ref. With *read_presets*, a stored server preset name is a provider.
    """
    if routes_to_native_gguf(raw):
        return True
    if model_format(raw) == ModelFormat.GGUF:
        return False
    prefix = raw.split("/", 1)[0]
    return prefix not in BUILTIN_PREFIXES and not (read_presets and route_for(prefix))


def _has_local_server_prefix(raw: str) -> bool:
    return local_server_for_key(raw.split("/", 1)[0]) is not None


@dataclass(frozen=True)
class ProviderModelRef:
    """Parsed model reference with provider routing information."""

    raw: str
    provider: str  # LOCAL_PROVIDER, a built-in prefix or the name of a server preset
    name: str  # provider-specific name with tag normalization applied

    @property
    def is_api(self) -> bool:
        return self.provider in API_PROVIDERS

    @property
    def is_local(self) -> bool:
        return self.provider == LOCAL_PROVIDER

    @property
    def is_preset(self) -> bool:
        """True when the provider is a stored server preset rather than a built-in prefix."""
        return self.is_remote and not self.is_api and local_server_for_key(self.provider) is None

    @property
    def is_remote(self) -> bool:
        """True if this model routes through a remote SDK (any non-``local`` provider)."""
        return self.provider != LOCAL_PROVIDER

    def for_openai_prefix(self) -> str:
        """Name with its canonical ``provider/model`` prefix (``ollama/llama3.2:1b``)."""
        spec = local_server_for_key(self.provider)
        if spec is not None:
            return spec.qualify(self.name)
        if self.is_remote:
            return f"{self.provider}/{self.name}"
        return self.name

    def for_display(self) -> str:
        """Human-readable name for UI."""
        return self.raw


def format_remote_ref(name: str, provider: str) -> str:
    """Render a remote model as a canonical ``provider/name`` ref.

    *provider* may be a routing key (``"ollama"``) or a backend display
    name (``"LM Studio"``); local-server labels are normalised to the
    routing key so the prefix survives. API providers fall through to
    their lowercase key unchanged. A label that is no built-in routing key
    (``"Remote"``) adds no prefix: the name stays as the server reported it.
    """
    spec = local_server_for_label(provider)
    key = spec.key if spec is not None else provider.lower()
    if key not in BUILTIN_PREFIXES:
        return name
    return ProviderModelRef(raw=name, provider=key, name=name).for_openai_prefix()


def canonical_model_ref(raw: str) -> str:
    """The canonical text of a model ref, decided from the text alone.

    A ref that names a stored server preset and a ref that names none both keep
    the text as written, so this reads no stored preset. The config validators call it.
    A ``#gguf`` qualifier reads as the plain ref, so config holds one spelling.
    A blank ref stays blank.
    """
    if not raw.strip():
        return ""
    return _classify(canonical_ref(raw), read_presets=False).for_openai_prefix()


def parse_model_ref(raw: str) -> ProviderModelRef:
    """Classify a model string and return the routing ref, native shape first.

    Native HuggingFace refs are ``<org>/<repo>/<file>.gguf``; that shape
    routes locally even when the org collides with an API provider prefix
    (``openai/``, ``mistral/``, ``deepseek/`` are real HF orgs). Local-server
    prefixes (``ollama/``, ``lm_studio/``) are exempt from the shape rule:
    those servers report model ids that can themselves look like GGUF paths
    (LM Studio 0.2.x uses full relative GGUF paths), so the prefix wins there.
    Remote providers use a built-in prefix or the name of a stored server preset.
    An absolute path is local on every platform, whatever its suffix.
    """
    return _classify(raw, read_presets=True)


def _classify(raw: str, *, read_presets: bool) -> ProviderModelRef:
    if routes_to_native_model(raw, read_presets=read_presets) or _is_windows_path(raw):
        return ProviderModelRef(raw=raw, provider=LOCAL_PROVIDER, name=raw)
    if "/" not in raw:
        known = ", ".join(f"{p}/" for p in sorted(BUILTIN_PREFIXES))
        raise for_client(
            ValueError(
                f"Model ref '{raw}' must be a HuggingFace ref "
                f"('<org>/<repo>/<filename>.gguf') or carry a known provider prefix ({known}) "
                "or the name of a server preset."
            )
        )
    prefix, rest = raw.split("/", 1)
    if prefix in API_PROVIDERS:
        return ProviderModelRef(raw=raw, provider=prefix, name=rest)
    spec = local_server_for_key(prefix)
    if spec is not None:
        return ProviderModelRef(raw=raw, provider=spec.key, name=spec.normalize_name(rest))
    route = route_for(prefix) if read_presets else None
    if route is not None:
        return ProviderModelRef(raw=raw, provider=route.name, name=rest)
    return ProviderModelRef(raw=raw, provider=LOCAL_PROVIDER, name=raw)


def _folded(name: str) -> str:
    return name.lower().replace(" ", "-")


def _name_rule(ref: ProviderModelRef, *, fold: bool) -> Callable[[str], str]:
    """The form in which the server of *ref* compares a bare model name."""
    spec = local_server_for_key(ref.provider)
    own_key = spec.name_key if spec else str
    key = _folded if fold else str
    return lambda name: key(own_key(name))


def listing_contains(ref: ProviderModelRef, listed: Iterable[str], *, fold: bool) -> bool:
    """True when *listed* holds the model *ref* names, matched by its full reference.

    A listed entry matches by its canonical ref. A remote ref also matches the bare name
    its server lists, by the server's own rule (Ollama's ``:latest`` and letter case).
    With *fold*, both sides ignore case and read spaces as dashes for every server.
    """
    key = _folded if fold else str
    entries = list(listed)
    if key(canonical_ref(ref.raw)) in {key(canonical_ref(entry)) for entry in entries}:
        return True
    if not ref.is_remote:
        return False
    rule = _name_rule(ref, fold=fold)
    return rule(ref.name) in {rule(entry) for entry in entries}


def sole_listed_ref(ref: ProviderModelRef, refs: Iterable[str]) -> str | None:
    """The one of *refs* that names the model of *ref* in any spelling.

    *refs* carry the prefix of *ref*. None when no name matches, or when more than one does.
    """
    prefix = ref.raw.partition("/")[0] + "/"
    rule = _name_rule(ref, fold=True)
    found = {held for held in refs if rule(held.removeprefix(prefix)) == rule(ref.name)}
    return found.pop() if len(found) == 1 else None


def same_server_model(ref: str, other: str) -> bool:
    """Whether two refs are spellings of one model of the same local server."""
    prefix, _, name = ref.partition("/")
    other_prefix, _, other_name = other.partition("/")
    spec = local_server_for_key(prefix)
    if spec is None or other_prefix != prefix or routes_to_native_model(ref):
        return False
    return _folded(spec.name_key(name)) == _folded(spec.name_key(other_name))


def matching_listed_ref(ref: str, refs: Collection[str]) -> str | None:
    """The one of *refs* that names the model of *ref*, the exact string first.

    A ref of a local server matches by the rule of that server, a hosted one exactly.
    """
    if ref in refs:
        return ref
    if routes_to_native_model(ref):
        return matching_ref(ref, [held for held in refs if routes_to_native_model(held)])
    prefix, _, name = ref.partition("/")
    spec = local_server_for_key(prefix)
    if spec is None:
        return None
    of_server = (held for held in refs if held.startswith(spec.wire_prefix))
    key = spec.name_key(name)
    return min(
        (held for held in of_server if spec.name_key(held.removeprefix(spec.wire_prefix)) == key),
        default=None,
    )


def default_first(refs: list[str], default_ref: str) -> list[str]:
    """Order so *default_ref* leads, leaving the rest in their existing order."""
    if default_ref not in refs:
        return list(refs)
    return [default_ref, *(ref for ref in refs if ref != default_ref)]


# Samplers the Anthropic API has no field for.
_ANTHROPIC_UNSUPPORTED = ("seed", "frequency_penalty", "presence_penalty")


def _refuse_unsupported(
    options: dict[str, Any], ref: ProviderModelRef, unsupported: tuple[str, ...]
) -> None:
    """Raise a bad-request error when *options* sets a name in *unsupported* to any value."""
    refused = [name for name in unsupported if options.get(name) is not None]
    if refused:
        raise for_client(
            ProviderError(
                f"The provider rejected the request for {ref.raw}. "
                f"It does not support {', '.join(refused)}. Remove the setting and try again.",
                kind=ProviderErrorKind.BAD_REQUEST,
            )
        )


def translate_options(options: dict[str, Any], ref: ProviderModelRef) -> dict[str, Any]:
    """Translate generation options for the target provider.

    A local ref forced through the SDK keeps the raw filtered options; an API ref
    gets the shared per-call mapping (``num_predict`` -> ``max_tokens``, drop
    ``num_ctx``) plus a ``top_k``, ``min_p`` and ``repeat_penalty`` drop: hosted APIs do not
    take them, so dropping them keeps the wire request clean. An Anthropic ref
    refuses a ``seed`` or penalty set to any value, zero included, with a bad-request
    error, with or without ``response_format``; it drops a seed that is a
    :class:`ChosenSeed` instead of refusing it.
    ``cache_prompt`` is a llama-server field, and no ref here gets it.
    """
    if not ref.is_api:
        filtered = filter_options(options)
        filtered.pop("cache_prompt", None)
        filtered.pop(REASONING_OPTION, None)
        think = filtered.pop("think", None)
        if think is False and ref.provider == ModelSource.OLLAMA:
            # Ollama maps reasoning_effort onto its think field; any value
            # outside low/medium/high turns thinking off.
            filtered["reasoning_effort"] = OLLAMA_NO_THINKING
        return filtered
    api_options = normalize_generation_options(options)
    api_options.pop(REASONING_OPTION, None)
    if ref.provider == "anthropic":
        # A seed lilbee chose is not the user's to remove, so it is dropped, not refused.
        chosen = isinstance(options.get("seed"), ChosenSeed)
        _refuse_unsupported(
            {k: v for k, v in api_options.items() if not (chosen and k == "seed")},
            ref,
            _ANTHROPIC_UNSUPPORTED,
        )
        for name in _ANTHROPIC_UNSUPPORTED:
            api_options.pop(name, None)
    api_options.pop("cache_prompt", None)
    api_options.pop("top_k", None)
    api_options.pop("min_p", None)
    api_options.pop("repeat_penalty", None)
    api_options.pop("think", None)
    return api_options
