"""Tests for providers.model_ref: model reference parsing and option translation."""

from __future__ import annotations

import pytest

from lilbee.catalog.refs import hf_repo_from_ref
from lilbee.core.config import Config
from lilbee.modelhub.model_manager.types import RemoteModel
from lilbee.providers.base import ChosenSeed, ProviderError, ProviderErrorKind, aux_options
from lilbee.providers.engine_params import chat_options_to_kwargs
from lilbee.providers.model_ref import (
    ProviderModelRef,
    format_remote_ref,
    is_native_gguf_ref,
    parse_model_ref,
    routes_to_native_gguf,
    translate_options,
)

# Canonical native HF ref for tests that need a local model.
_LOCAL_REF = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"

# One local GGUF file, spelled for each platform. The Windows spellings must
# classify like the POSIX one.
_POSIX_GGUF_PATH = "/home/u/models/MiniMax.gguf"
_WINDOWS_GGUF_PATHS = [
    pytest.param(r"C:\Users\u\models\MiniMax.gguf", id="drive-letter-backslash"),
    pytest.param("C:/Users/u/models/MiniMax.gguf", id="drive-letter-forward-slash"),
    pytest.param(r"\\fileserver\share\models\MiniMax.gguf", id="unc-share"),
]

# A model file without the GGUF suffix, spelled for each platform.
_POSIX_MODEL_PATH = "/home/u/fits/blobs/tmp1.standin"
_WINDOWS_MODEL_PATHS = [
    pytest.param(r"C:\Users\u\fits\blobs\tmp1.standin", id="drive-letter-backslash"),
    pytest.param("C:/Users/u/fits/blobs/tmp1.standin", id="drive-letter-forward-slash"),
    pytest.param(r"\\fileserver\share\blobs\tmp1.standin", id="unc-share"),
    pytest.param(r"C:\Users\Ada L\my fits\tmp1.standin", id="blanks"),
]


class TestParseModelRef:
    def test_native_hf_ref(self) -> None:
        ref = parse_model_ref(_LOCAL_REF)
        assert ref.provider == "local"
        assert ref.name == _LOCAL_REF
        assert ref.raw == _LOCAL_REF

    def test_bare_hf_repo_is_local(self) -> None:
        """A bare ``<org>/<repo>`` (no filename) is treated as a local ref."""
        ref = parse_model_ref("Qwen/Qwen3-8B-GGUF")
        assert ref.provider == "local"
        assert ref.name == "Qwen/Qwen3-8B-GGUF"

    @pytest.mark.parametrize("org", ["openai", "mistral", "deepseek"])
    def test_native_gguf_shape_wins_over_api_provider_prefix(self, org: str) -> None:
        """A real HF org colliding with an API provider prefix still routes locally for GGUFs."""
        raw = f"{org}/Some-Model-GGUF/some-model-Q4_K_M.gguf"
        ref = parse_model_ref(raw)
        assert ref.provider == "local"
        assert ref.name == raw

    def test_lm_studio_gguf_path_id_routes_to_lm_studio(self) -> None:
        """LM Studio 0.2.x reports model ids as relative GGUF paths; the prefix wins."""
        ref = parse_model_ref("lm_studio/TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf")
        assert ref.provider == "lm_studio"
        assert ref.name == "TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf"

    def test_ollama_gguf_path_id_routes_to_ollama(self) -> None:
        """An Ollama-prefixed id that looks like a GGUF path stays with Ollama."""
        ref = parse_model_ref("ollama/some/dir/model.gguf")
        assert ref.provider == "ollama"

    def test_native_gguf_shape_check(self) -> None:
        assert is_native_gguf_ref("openai/Repo-GGUF/file.gguf") is True
        # Case-sensitive on purpose: hf_repo_from_ref only matches ".gguf".
        assert is_native_gguf_ref("openai/Repo-GGUF/sub/file.GGUF") is False
        assert is_native_gguf_ref("openai/gpt-4o") is False
        assert is_native_gguf_ref("ollama/llama3:8b") is False
        assert is_native_gguf_ref("file.gguf") is False

    def test_ollama_prefix(self) -> None:
        ref = parse_model_ref("ollama/qwen3:8b")
        assert ref.provider == "ollama"
        assert ref.name == "qwen3:8b"

    def test_ollama_prefix_bare_name(self) -> None:
        ref = parse_model_ref("ollama/qwen3")
        assert ref.provider == "ollama"
        assert ref.name == "qwen3:latest"

    def test_lm_studio_prefix(self) -> None:
        ref = parse_model_ref("lm_studio/qwen2.5-7b-instruct")
        assert ref.provider == "lm_studio"
        assert ref.name == "qwen2.5-7b-instruct"

    def test_lm_studio_prefix_does_not_append_latest_tag(self) -> None:
        """LM Studio ids are used verbatim; only Ollama appends ``:latest``."""
        ref = parse_model_ref("lm_studio/some-model")
        assert ref.provider == "lm_studio"
        assert ref.name == "some-model"

    def test_openai_prefix(self) -> None:
        ref = parse_model_ref("openai/gpt-4o")
        assert ref.provider == "openai"
        assert ref.name == "gpt-4o"

    def test_anthropic_prefix(self) -> None:
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        assert ref.provider == "anthropic"
        assert ref.name == "claude-sonnet-4-20250514"

    def test_gemini_prefix(self) -> None:
        ref = parse_model_ref("gemini/gemini-2.5-pro")
        assert ref.provider == "gemini"
        assert ref.name == "gemini-2.5-pro"

    def test_openrouter_prefix_carries_nested_path(self) -> None:
        """OpenRouter model ids embed a nested path; only the leading segment is the provider."""
        ref = parse_model_ref("openrouter/anthropic/claude-3.5-sonnet")
        assert ref.provider == "openrouter"
        assert ref.name == "anthropic/claude-3.5-sonnet"
        assert ref.is_api is True
        assert ref.for_openai_prefix() == "openrouter/anthropic/claude-3.5-sonnet"

    def test_mistral_prefix(self) -> None:
        ref = parse_model_ref("mistral/codestral-latest")
        assert ref.provider == "mistral"
        assert ref.name == "codestral-latest"
        assert ref.is_api is True

    def test_deepseek_prefix(self) -> None:
        ref = parse_model_ref("deepseek/deepseek-chat")
        assert ref.provider == "deepseek"
        assert ref.name == "deepseek-chat"
        assert ref.is_api is True

    def test_bare_name_tag_rejected(self) -> None:
        """A bare ``name:tag`` lacks a provider prefix and is rejected."""
        with pytest.raises(ValueError, match="must be a HuggingFace ref"):
            parse_model_ref("qwen3:0.6b")

    def test_unprefixed_bare_name_rejected(self) -> None:
        """A bare name with no ``/`` is rejected."""
        with pytest.raises(ValueError, match="must be a HuggingFace ref"):
            parse_model_ref("qwen3")

    def test_empty_string_rejected(self) -> None:
        with pytest.raises(ValueError):
            parse_model_ref("")


class TestRoutesToNativeGguf:
    """The exemption-aware shape check shared by parsing and rerank routing."""

    def test_native_gguf_shape_routes_native(self) -> None:
        assert routes_to_native_gguf(_LOCAL_REF) is True

    def test_local_server_prefix_is_exempt_from_shape_rule(self) -> None:
        assert routes_to_native_gguf("lm_studio/TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf") is False
        assert routes_to_native_gguf("ollama/some/dir/model.gguf") is False

    def test_non_gguf_ref_does_not_route_native(self) -> None:
        assert routes_to_native_gguf("openai/gpt-4o") is False


def _classification(raw: str) -> tuple[bool, bool, str, bool]:
    """Every verdict the classifier reaches for *raw*, as one comparable tuple."""
    ref = parse_model_ref(raw)
    return (
        is_native_gguf_ref(raw),
        routes_to_native_gguf(raw),
        ref.provider,
        ref.name == raw,
    )


class TestWindowsPathParity:
    """A Windows absolute GGUF path classifies like its POSIX equivalent."""

    @pytest.mark.parametrize("raw", _WINDOWS_GGUF_PATHS)
    def test_windows_path_classifies_like_the_posix_path(self, raw: str) -> None:
        """Asserted against the POSIX verdict, not a literal, so the two cannot drift."""
        assert _classification(raw) == _classification(_POSIX_GGUF_PATH)

    @pytest.mark.parametrize("raw", _WINDOWS_MODEL_PATHS)
    def test_a_path_without_the_gguf_suffix_classifies_like_the_posix_path(self, raw: str) -> None:
        assert _classification(raw) == _classification(_POSIX_MODEL_PATH)
        assert parse_model_ref(raw).is_local

    @pytest.mark.parametrize(
        ("raw", "provider"),
        [
            ("org/name", "local"),
            ("org/name:Q4_K_M", "local"),
            ("a/b:c", "local"),
            ("ollama/qwen3:8b", "ollama"),
            ("ollama/a:latest", "ollama"),
            ("openrouter/org/name:free", "openrouter"),
        ],
    )
    def test_a_colon_in_a_ref_is_no_drive_letter(self, raw: str, provider: str) -> None:
        ref = parse_model_ref(raw)
        assert (ref.provider, ref.raw) == (provider, raw)

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("a:latest", id="one-letter-name-and-tag"),
            pytest.param("qwen3:8b", id="name-and-tag"),
            pytest.param(r"C:fits\tmp1.standin", id="drive-relative"),
            pytest.param(r"fits\tmp1.standin", id="relative"),
        ],
    )
    def test_a_name_that_is_no_absolute_path_is_still_refused(self, raw: str) -> None:
        with pytest.raises(ValueError, match="must be a HuggingFace ref"):
            parse_model_ref(raw)

    @pytest.mark.parametrize("raw", [*_WINDOWS_GGUF_PATHS, *_WINDOWS_MODEL_PATHS])
    def test_config_accepts_a_windows_chat_model(self, raw: str) -> None:
        """The write boundary every entry point shares takes the path unchanged."""
        assert Config(chat_model=raw).chat_model == raw

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param(r"C:models\MiniMax.gguf", id="drive-relative"),
            pytest.param(r"C:MiniMax.gguf", id="drive-relative-bare"),
        ],
    )
    def test_a_drive_relative_path_is_not_native(self, raw: str) -> None:
        """A drive-qualified relative path names no file the fleet can load."""
        assert is_native_gguf_ref(raw) is False

    def test_a_backslash_path_is_not_read_as_a_hugging_face_repo(self) -> None:
        """Repo extraction leaves a drive path alone, so nothing pulls from it."""
        raw = r"C:\Users\u\models\MiniMax.gguf"
        assert hf_repo_from_ref(raw) == raw

    @pytest.mark.parametrize(
        ("raw", "routes_native"),
        [
            pytest.param(_LOCAL_REF, True, id="hf-native-ref"),
            pytest.param("openai/gpt-4o", False, id="api-provider-ref"),
            pytest.param(
                "lm_studio/TheBloke/phi-2-GGUF/phi-2.Q4_K_M.gguf",
                False,
                id="local-server-gguf-id",
            ),
        ],
    )
    def test_the_windows_spelling_does_not_move_other_refs(
        self, raw: str, routes_native: bool
    ) -> None:
        """The HF shape rule and the local-server exemption keep their verdicts."""
        assert routes_to_native_gguf(raw) is routes_native

    def test_a_drive_letter_after_a_provider_prefix_is_not_a_root(self) -> None:
        """Only a drive letter that anchors the ref counts, so a prefixed id keeps its provider."""
        raw = r"lm_studio/C:\models\phi-2.gguf"
        assert is_native_gguf_ref(raw) is False
        assert parse_model_ref(raw).provider == "lm_studio"


class TestProviderModelRefProperties:
    def test_api_model_is_api(self) -> None:
        ref = parse_model_ref("openai/gpt-4o")
        assert ref.is_api is True
        assert ref.is_local is False
        assert ref.is_remote is True

    def test_local_model_is_local(self) -> None:
        ref = parse_model_ref(_LOCAL_REF)
        assert ref.is_local is True
        assert ref.is_api is False
        assert ref.is_remote is False

    def test_ollama_model_is_remote(self) -> None:
        ref = parse_model_ref("ollama/qwen3:8b")
        assert ref.is_remote is True
        assert ref.is_api is False
        assert ref.is_local is False

    def test_lm_studio_model_is_remote(self) -> None:
        ref = parse_model_ref("lm_studio/qwen2.5-7b-instruct")
        assert ref.is_remote is True
        assert ref.is_api is False
        assert ref.is_local is False


class TestForOpenaiPrefix:
    def test_ollama_model(self) -> None:
        ref = parse_model_ref("ollama/qwen3:8b")
        assert ref.for_openai_prefix() == "ollama/qwen3:8b"

    def test_openai_model(self) -> None:
        ref = parse_model_ref("openai/gpt-4o")
        assert ref.for_openai_prefix() == "openai/gpt-4o"

    def test_anthropic_model(self) -> None:
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        assert ref.for_openai_prefix() == "anthropic/claude-sonnet-4-20250514"

    def test_lm_studio_model(self) -> None:
        ref = parse_model_ref("lm_studio/qwen2.5-7b-instruct")
        assert ref.for_openai_prefix() == "lm_studio/qwen2.5-7b-instruct"

    def test_local_model(self) -> None:
        ref = parse_model_ref(_LOCAL_REF)
        assert ref.for_openai_prefix() == _LOCAL_REF


class TestForDisplay:
    def test_preserves_raw(self) -> None:
        ref = parse_model_ref("openai/gpt-4o")
        assert ref.for_display() == "openai/gpt-4o"


class TestFormatRemoteRef:
    def test_openai_provider_lowercases_and_prefixes(self) -> None:
        model = RemoteModel(
            name="gpt-4o", task="chat", family="", parameter_size="", provider="OpenAI"
        )
        assert format_remote_ref(model.name, model.provider) == "openai/gpt-4o"

    def test_anthropic_provider(self) -> None:
        model = RemoteModel(
            name="claude-sonnet-4-20250514",
            task="chat",
            family="",
            parameter_size="",
            provider="Anthropic",
        )
        assert format_remote_ref(model.name, model.provider) == "anthropic/claude-sonnet-4-20250514"

    def test_ollama_provider_uses_ollama_prefix(self) -> None:
        model = RemoteModel(
            name="qwen3:8b",
            task="chat",
            family="",
            parameter_size="",
            provider="Ollama",
        )
        assert format_remote_ref(model.name, model.provider) == "ollama/qwen3:8b"

    def test_lm_studio_display_name_normalizes_to_routing_key(self) -> None:
        """The ``"LM Studio"`` display name must map to the ``lm_studio/`` prefix.

        Lower-casing alone would yield ``"lm studio"`` and silently drop the
        prefix, corrupting the stored ``chat_model`` ref; the display->key
        normalization in ``format_remote_ref`` prevents that.
        """
        model = RemoteModel(
            name="qwen2.5-7b-instruct",
            task="chat",
            family="",
            parameter_size="",
            provider="LM Studio",
        )
        ref = format_remote_ref(model.name, model.provider)
        assert ref == "lm_studio/qwen2.5-7b-instruct"
        # Round-trips back through the parser without losing the prefix.
        assert parse_model_ref(ref).provider == "lm_studio"

    def test_lm_studio_routing_key_form(self) -> None:
        assert format_remote_ref("some-model", "lm_studio") == "lm_studio/some-model"

    def test_openrouter_with_nested_path(self) -> None:
        """OpenRouter model ids carry a vendor/model path that must round-trip."""
        ref = format_remote_ref("anthropic/claude-3.5-sonnet", "OpenRouter")
        assert ref == "openrouter/anthropic/claude-3.5-sonnet"
        # Round-trip back through the parser without double-prefixing.
        parsed = parse_model_ref(ref)
        assert parsed.provider == "openrouter"
        assert parsed.for_openai_prefix() == ref

    def test_mistral_provider(self) -> None:
        ref = format_remote_ref("codestral-latest", "Mistral")
        assert ref == "mistral/codestral-latest"

    def test_deepseek_provider(self) -> None:
        ref = format_remote_ref("deepseek-chat", "DeepSeek")
        assert ref == "deepseek/deepseek-chat"

    @pytest.mark.parametrize(
        ("name", "provider", "expected"),
        [
            pytest.param("gpt-4o", "OpenAI", "openai/gpt-4o", id="api-display-label"),
            pytest.param("gpt-4o", "openai", "openai/gpt-4o", id="api-routing-key"),
            pytest.param("qwen3:8b", "ollama", "ollama/qwen3:8b", id="ollama-key"),
            pytest.param("m", "LM Studio", "lm_studio/m", id="lm-studio-label"),
            pytest.param("m", "lm_studio", "lm_studio/m", id="lm-studio-key"),
            pytest.param("chat:latest", "Remote", "chat:latest", id="remote-label-bare-name"),
            pytest.param(
                "ollama/remote-chat:latest",
                "Remote",
                "ollama/remote-chat:latest",
                id="remote-label-prefixed-name",
            ),
            pytest.param("m", "mypreset", "m", id="preset-name-is-no-discovery-label"),
        ],
    )
    def test_prefix_follows_the_built_in_routing_key(
        self, name: str, provider: str, expected: str
    ) -> None:
        assert format_remote_ref(name, provider) == expected

    def test_remote_label_keeps_the_prefix_the_name_carries(self) -> None:
        """A prefixed name under the ``Remote`` label routes to its own server, once prefixed."""
        parsed = parse_model_ref(format_remote_ref("ollama/remote-chat:latest", "Remote"))
        assert (parsed.provider, parsed.name) == ("ollama", "remote-chat:latest")

    def test_a_preset_ref_keeps_its_preset_prefix(self) -> None:
        ref = ProviderModelRef(raw="wired/m", provider="wired", name="m")
        assert ref.for_openai_prefix() == "wired/m"


class TestTranslateOptions:
    def test_api_model_strips_local_options(self) -> None:
        ref = parse_model_ref("openai/gpt-4o")
        opts = {"temperature": 0.7, "num_predict": 1024, "num_ctx": 4096, "top_k": 40}
        result = translate_options(opts, ref)
        assert result == {"temperature": 0.7, "max_tokens": 1024}
        assert "num_predict" not in result
        assert "num_ctx" not in result
        assert "top_k" not in result

    @pytest.mark.parametrize("raw", ["openai/gpt-4o", "anthropic/claude-sonnet-4-20250514"])
    def test_api_ref_sends_no_local_only_option(self, raw: str) -> None:
        """A hosted body rejects keys it does not know, so the local-only three never travel."""
        opts = {"temperature": 0.7, "num_ctx": 4096, "top_k": 40, "repeat_penalty": 1.1}
        assert translate_options(opts, parse_model_ref(raw)) == {"temperature": 0.7}

    @pytest.mark.parametrize("raw", ["openai/gpt-4o", "anthropic/claude-sonnet-4-20250514"])
    def test_api_ref_drops_min_p(self, raw: str) -> None:
        """A hosted body has no min_p field, so a per-request min_p never travels."""
        opts = {"temperature": 0.7, "min_p": 0.5}
        assert translate_options(opts, parse_model_ref(raw)) == {"temperature": 0.7}

    def test_local_ref_keeps_min_p(self) -> None:
        opts = {"min_p": 0.5}
        assert translate_options(opts, parse_model_ref("ollama/llama3.2:1b")) == opts

    def test_local_ref_keeps_all_three_local_only_options(self) -> None:
        opts = {"num_ctx": 4096, "top_k": 40, "repeat_penalty": 1.1}
        assert translate_options(opts, parse_model_ref("ollama/llama3.2:1b")) == opts

    def test_local_model_keeps_options(self) -> None:
        ref = parse_model_ref(_LOCAL_REF)
        opts = {"temperature": 0.7, "num_predict": 1024, "num_ctx": 4096}
        result = translate_options(opts, ref)
        assert result == {"temperature": 0.7, "num_predict": 1024, "num_ctx": 4096}

    def test_api_model_without_num_predict(self) -> None:
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        opts = {"temperature": 0.5}
        result = translate_options(opts, ref)
        assert result == {"temperature": 0.5}

    def test_empty_options(self) -> None:
        ref = parse_model_ref("openai/gpt-4o")
        result = translate_options({}, ref)
        assert result == {}

    def test_api_model_drops_think(self) -> None:
        """Hosted APIs have no chat_template_kwargs; think never hits the wire."""
        ref = parse_model_ref("openai/gpt-4o")
        result = translate_options({"temperature": 0.5, "think": False}, ref)
        assert result == {"temperature": 0.5}

    @pytest.mark.parametrize(
        ("raw", "reasoning_effort"),
        [
            pytest.param("ollama/llama3.2:1b", "none", id="ollama-turns-thinking-off"),
            pytest.param("lm_studio/qwen3-8b", None, id="lm-studio-has-no-switch"),
            pytest.param(_LOCAL_REF, None, id="native-ref-through-the-sdk"),
        ],
    )
    def test_local_ref_through_sdk_translates_think(
        self, raw: str, reasoning_effort: str | None
    ) -> None:
        """Ollama honors think through reasoning_effort; the other SDK paths have no switch."""
        ref = parse_model_ref(raw)
        result = translate_options({"temperature": 0.5, "think": False}, ref)
        assert "think" not in result
        assert result.get("reasoning_effort") == reasoning_effort

    def test_think_left_on_sends_no_reasoning_effort(self) -> None:
        ref = parse_model_ref("ollama/llama3.2:1b")
        assert "reasoning_effort" not in translate_options({"think": True}, ref)

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("seed", 0),
            ("seed", 7),
            ("frequency_penalty", 0.0),
            ("frequency_penalty", 0.5),
            ("presence_penalty", 0.0),
            ("presence_penalty", -0.5),
        ],
        ids=str,
    )
    def test_anthropic_refuses_any_value_without_response_format(
        self, option: str, value: float
    ) -> None:
        """Zero counts as set: the request is refused before any call, as litellm refused it."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        with pytest.raises(ProviderError, match=option) as caught:
            translate_options({"temperature": 0.5, option: value}, ref)
        assert caught.value.kind is ProviderErrorKind.BAD_REQUEST

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("seed", 0),
            ("seed", 7),
            ("frequency_penalty", 0.0),
            ("frequency_penalty", 0.5),
            ("presence_penalty", 0.0),
            ("presence_penalty", -0.5),
        ],
        ids=str,
    )
    def test_anthropic_refuses_any_value_with_response_format(
        self, option: str, value: float
    ) -> None:
        """A response_format does not excuse the three options: they are refused, not dropped."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        with pytest.raises(ProviderError, match=option) as caught:
            translate_options(
                {"temperature": 0.5, "response_format": {"type": "json_object"}, option: value},
                ref,
            )
        assert caught.value.kind is ProviderErrorKind.BAD_REQUEST

    def test_anthropic_keeps_response_format_and_drops_a_chosen_seed(self) -> None:
        """An internal structured call keeps its reply format; lilbee's own seed is dropped."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        reply_format = {"type": "json_object"}
        options = aux_options(64, seed=ChosenSeed(42), response_format=reply_format)
        assert translate_options(options, ref) == {
            "max_tokens": 64,
            "response_format": reply_format,
        }

    def test_anthropic_drops_the_seed_of_an_internal_call(self) -> None:
        """A search seeds its LLM steps; a provider with no seed still answers them."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        assert translate_options(aux_options(64, seed=ChosenSeed(42)), ref) == {"max_tokens": 64}

    @pytest.mark.parametrize(
        "model", ["anthropic/claude-sonnet-4-20250514", "openai/gpt-4o", "ollama/qwen3"], ids=str
    )
    def test_only_llama_server_gets_the_prompt_cache_field(self, model: str) -> None:
        options = aux_options(64, cache_prompt=False)
        assert "cache_prompt" not in translate_options(options, parse_model_ref(model))

    def test_llama_server_gets_the_prompt_cache_field(self) -> None:
        kwargs = chat_options_to_kwargs(aux_options(64, cache_prompt=False))
        assert kwargs["cache_prompt"] is False

    @pytest.mark.parametrize("think", [True, False], ids=str)
    def test_anthropic_refuses_the_seed_of_a_user_chat_that_sets_think(self, think: bool) -> None:
        """A user seed beside a think setting is still the user's: the refusal names it."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        with pytest.raises(ProviderError) as caught:
            translate_options({"seed": 7, "think": think}, ref)
        assert "seed" in str(caught.value)

    def test_anthropic_refuses_a_user_seed_on_an_internal_call(self) -> None:
        """An internal call that carries the user's own seed gets the refusal too."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        with pytest.raises(ProviderError):
            translate_options(aux_options(64, seed=7), ref)

    def test_anthropic_refuses_a_user_seed_beside_an_empty_response_format(self) -> None:
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        with pytest.raises(ProviderError, match="seed"):
            translate_options({"temperature": 0.5, "response_format": {}, "seed": 7}, ref)

    @pytest.mark.parametrize("option", ["seed", "frequency_penalty", "presence_penalty"], ids=str)
    def test_anthropic_sends_an_unset_option_unchanged(self, option: str) -> None:
        """None and absent are the same: nothing is refused and nothing is added."""
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        assert translate_options({"temperature": 0.5, option: None}, ref) == {"temperature": 0.5}
        assert translate_options({"temperature": 0.5}, ref) == {"temperature": 0.5}

    def test_anthropic_refusal_names_only_the_options_set(self) -> None:
        ref = parse_model_ref("anthropic/claude-sonnet-4-20250514")
        with pytest.raises(ProviderError) as caught:
            translate_options({"seed": 0, "presence_penalty": 0.5, "frequency_penalty": None}, ref)
        assert "seed" in str(caught.value)
        assert "presence_penalty" in str(caught.value)
        assert "frequency_penalty" not in str(caught.value)

    @pytest.mark.parametrize("raw", ["openai/gpt-4o", "ollama/llama3.2:1b"])
    def test_other_refs_keep_seed_and_penalties(self, raw: str) -> None:
        opts = {"seed": 7, "frequency_penalty": 0.1, "presence_penalty": 0.2}
        assert translate_options(opts, parse_model_ref(raw)) == opts


class TestChatOptionsThink:
    def test_think_false_maps_to_template_kwargs(self) -> None:
        from lilbee.providers.engine_params import chat_options_to_kwargs

        result = chat_options_to_kwargs({"num_predict": 100, "think": False})
        assert result["max_tokens"] == 100
        assert result["chat_template_kwargs"] == {"enable_thinking": False}
        assert "think" not in result

    def test_absent_think_adds_no_template_kwargs(self) -> None:
        from lilbee.providers.engine_params import chat_options_to_kwargs

        result = chat_options_to_kwargs({"num_predict": 100})
        assert "chat_template_kwargs" not in result


# Options a chat caller can supply; both backends must agree on num_predict and
# never emit a key the receiving SDK errors on.
_SHARED_OPTIONS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "seed": 123,
    "num_predict": 1024,
    "repeat_penalty": 1.1,
    "num_ctx": 4096,
}

# The local chat-option translation emits these keys and nothing else from the
# option set; the llama-server request builder consumes exactly this set, so any
# extra key (num_ctx, num_predict) is a translation bug.
_LOCAL_CHAT_OPTION_KEYS = frozenset(
    {"temperature", "top_p", "top_k", "seed", "max_tokens", "repeat_penalty"}
)


class TestChatOptionTranslationParity:
    """Differential gate: same options through local-engine vs API translation.

    Pins the intentional divergence so the two paths can't silently drift:
    the local llama-server path keeps top_k/repeat_penalty and renames
    num_predict->max_tokens; the API path additionally strips top_k/repeat_penalty/num_ctx.
    Both rename num_predict consistently and neither leaks a key its backend
    would reject.
    """

    def _local(self) -> dict[str, object]:
        from lilbee.providers.engine_params import chat_options_to_kwargs

        return chat_options_to_kwargs(dict(_SHARED_OPTIONS))

    def _api(self) -> dict[str, object]:
        ref = parse_model_ref("openai/gpt-4o")
        return translate_options(dict(_SHARED_OPTIONS), ref)

    def test_num_predict_renamed_consistently(self) -> None:
        """Both backends speak max_tokens, not num_predict."""
        for translated in (self._local(), self._api()):
            assert translated["max_tokens"] == 1024
            assert "num_predict" not in translated

    def test_local_translation_keeps_local_only_params(self) -> None:
        """The local engine honors top_k and repeat_penalty, so they survive."""
        translated = self._local()
        assert translated["top_k"] == 40
        assert translated["repeat_penalty"] == 1.1

    def test_api_drops_top_k(self) -> None:
        """Hosted providers ignore top_k, so the API path strips it."""
        assert "top_k" not in self._api()

    def test_neither_path_leaks_num_ctx(self) -> None:
        """num_ctx is a model-load param; it must never reach a per-call request."""
        assert "num_ctx" not in self._local()
        assert "num_ctx" not in self._api()

    def test_local_translation_emits_only_supported_keys(self) -> None:
        """Every emitted key is one the llama-server request builder accepts."""
        translated = self._local()
        assert set(translated) <= _LOCAL_CHAT_OPTION_KEYS
