"""Tests for Config (pydantic-settings BaseSettings) and env var overrides."""

import datetime
import json
import logging
import os
import re
import subprocess
import sys
import types
from enum import Enum
from pathlib import Path
from typing import Union, get_args, get_origin
from unittest import mock
from urllib.parse import quote

import pytest
from pydantic import ValidationError

from conftest import PICKS_CHAT, PICKS_RERANK, PICKS_VISION, clean_env
from lilbee.app.services import get_services
from lilbee.core.config import (
    CHUNKS_TABLE,
    DEFAULT_IGNORE_DIRS,
    SOURCES_TABLE,
    Config,
    RefusedVariableError,
    cfg,
    config_scope,
    refuse_environment,
    validate_ocr_timeout,
)
from lilbee.core.config.defaults import DEFAULT_CORS_ORIGIN_REGEX, env_var_name
from lilbee.core.config.enums import ChatMode, FtsLanguage, KvCacheType, OcrMode
from lilbee.core.config.model import (
    _TAKES_DEFAULT_WHEN_REFUSED,
    SERVICE_ONLY_FIELDS,
    _refusals,
    _TomlSource,
    env_value,
    refusal_sentence,
    value_is_set,
)
from lilbee.core.config.resolve import read_layers
from tests._sys_modules import inject_modules

_SAMPLE_CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"
_SAMPLE_EMBED_REF = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"
_SAMPLE_VISION_REF = "Qwen/Qwen2.5-VL-3B-Instruct-GGUF/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
_SECRET_ADDRESS = "http://user:s3cret@ollama:abc"


class TestFromEnvDefaults:
    def test_default_values(self, tmp_path):
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            mock.patch(
                "lilbee.core.system._read_total_memory_bytes",
                return_value=8 * 1024**3,
            ),
        ):
            c = Config()
            assert c.chat_model == ""
            assert c.embedding_model == ""
            assert c.embedding_dim == 768
            assert c.chunk_size == 512
            assert c.chunk_overlap == 100
            assert c.max_embed_chars == 2000
            assert c.top_k == 12
            assert c.max_distance == 0.75
            assert c.json_mode is False
            # Ingest workers auto-size to one per GPU; 1 keeps ingest in-process.
            assert c.ingest_processes == 0
            # Memory-budget defaults: q8_0 KV halves per-token cost vs f16,
            # 8K target keeps the working window inside chat-with-RAG needs,
            # and ``None`` num_ctx_max lets the model's training_ctx be the
            # only ceiling on hosts with the RAM to back it.
            from lilbee.core.config.enums import KvCacheType

            assert c.kv_cache_type is KvCacheType.Q8_0
            assert c.chat_n_ctx_target == 8192
            assert c.num_ctx_max is None
            # Wiki is opt-in: the Wiki view tab and the chat ModelBar's
            # scope picker only appear when the user explicitly enables it.
            assert c.wiki is False
            # Local-server URLs default blank; the resolver fills the spec
            # default so the literal lives only in the spec.
            assert c.ollama_base_url == ""
            assert c.lm_studio_base_url == ""

    def test_local_server_urls_strip_trailing_slash(self):
        c = Config(
            ollama_base_url="http://box:11434/",
            lm_studio_base_url="http://lm:1234/v1/",
        )
        assert c.ollama_base_url == "http://box:11434"
        assert c.lm_studio_base_url == "http://lm:1234/v1"

    def test_constants_unchanged(self):
        assert CHUNKS_TABLE == "chunks"
        assert SOURCES_TABLE == "_sources"
        assert "node_modules" in DEFAULT_IGNORE_DIRS

    def test_config_field_public_false_marker(self):
        """ConfigField(public=False) stores the flag in json_schema_extra."""
        from lilbee.core.config import ConfigField

        info = ConfigField(default="", writable=True, public=False)
        extra = info.json_schema_extra
        assert isinstance(extra, dict)
        assert extra.get("public") is False


class TestEnvVarOverrides:
    def test_lilbee_data_overrides_paths(self, tmp_path):
        with mock.patch.dict(os.environ, {"LILBEE_DATA": str(tmp_path)}):
            c = Config()
            assert c.data_root == tmp_path
            assert c.documents_dir == tmp_path / "documents"
            assert c.data_dir == tmp_path / "data"
            assert c.lancedb_dir == tmp_path / "data" / "lancedb"

    def test_data_root_expands_user_home(self):
        """A ~ in LILBEE_DATA_ROOT expands: systemd/.env deliver a literal '~'
        that would otherwise create a './~' tree and split a path-keyed lock."""
        env = clean_env()
        env.pop("LILBEE_DATA", None)
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        env["LILBEE_DATA_ROOT"] = "~/lilbee_expanduser_probe"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.data_root == Path.home() / "lilbee_expanduser_probe"
            assert c.lancedb_dir == Path.home() / "lilbee_expanduser_probe" / "data" / "lancedb"

    def test_symlinked_data_root_keys_the_same_paths_as_its_target(self, tmp_path):
        """Two spellings of one directory derive one set of lock paths."""
        real = tmp_path / "real_root"
        real.mkdir()
        link = tmp_path / "link_root"
        link.symlink_to(real)

        with mock.patch.dict(os.environ, {"LILBEE_DATA": str(real)}):
            direct = Config()
        with mock.patch.dict(os.environ, {"LILBEE_DATA": str(link)}):
            through_link = Config()

        assert through_link.data_root == direct.data_root
        assert through_link.data_dir == direct.data_dir
        assert through_link.lancedb_dir == direct.lancedb_dir

    def test_padded_data_env_finds_the_same_dir_for_root_and_config(self, tmp_path):
        """A padded LILBEE_DATA sends the root and its config.toml to one dir."""
        (tmp_path / "config.toml").write_text("top_k = 7\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"LILBEE_DATA": f"  {tmp_path}  "}):
            c = Config()
        assert c.data_root == tmp_path
        assert c.top_k == 7

    def test_relative_data_root_resolves_absolute(self, tmp_path, monkeypatch):
        """A relative root must not re-key on the process working directory."""
        (tmp_path / "kb").mkdir()
        monkeypatch.chdir(tmp_path)
        with mock.patch.dict(os.environ, {"LILBEE_DATA": "kb"}):
            c = Config()
        assert c.data_root.is_absolute()
        assert c.data_root == (tmp_path / "kb").resolve()

    def test_empty_data_root_falls_back_to_default_not_cwd(self):
        """An empty LILBEE_DATA_ROOT must resolve to the platform default, not
        the process cwd (which would make the data dir move with the launcher)."""
        env = clean_env()
        env.pop("LILBEE_DATA", None)
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        env["LILBEE_DATA_ROOT"] = ""
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.data_root != Path()
            assert c.data_root != Path.cwd()
            assert str(c.data_root).endswith("lilbee")
            # A raw blank string (direct construction / a string env source) hits
            # the same fall-through instead of resolving to Path(".") = cwd.
            c2 = Config(data_root="   ")
            assert c2.data_root != Path()
            assert c2.data_root != Path.cwd()
            assert str(c2.data_root).endswith("lilbee")

    def test_unresolvable_home_still_loads_config(self):
        """An unresolvable ~ still yields a usable root instead of raising.

        os.path.expanduser returns an unknown ~user unchanged; Path.expanduser
        raises.
        """
        from lilbee.core.system import canonical_data_root

        root = canonical_data_root("~nosuchuser_lilbee_probe/lilbee")
        assert root.is_absolute()
        assert str(root).endswith("lilbee")
        # The normal case still expands to the real home.
        assert canonical_data_root("~/lilbee") == Path.home() / "lilbee"

    def test_local_server_urls_from_env(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_OLLAMA_BASE_URL"] = "http://box:11434"
        env["LILBEE_LM_STUDIO_BASE_URL"] = "http://lm:1234/v1"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.ollama_base_url == "http://box:11434"
            assert c.lm_studio_base_url == "http://lm:1234/v1"

    def test_data_root_default_uses_platform(self):
        env = clean_env()
        # Skip the platform-default config.toml: a dev's persisted state
        # could carry refs the new validators reject.
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert str(c.data_root).endswith("lilbee")

    def test_module_import_canonicalizes_lilbee_data_env(self):
        """``lilbee.core.config`` exports ``LILBEE_DATA`` so spawned workers inherit it.

        Spawn-context workers re-import lilbee in a fresh process. The
        canonicalization at cfg construction means a worker spawned
        after lilbee has been imported once always sees a populated
        ``LILBEE_DATA`` and routes ``worker-*.log`` accordingly.
        """
        import lilbee.core.config  # noqa: F401  # ensure module-level side effect ran

        assert os.environ.get("LILBEE_DATA")

    def test_chat_model_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_CHAT_MODEL": "ollama/llama3:8b"}):
            c = Config()
            assert c.chat_model == "ollama/llama3:8b"

    def test_chat_model_override_native_hf_ref(self):
        ref = "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf"
        with mock.patch.dict(os.environ, {"LILBEE_CHAT_MODEL": ref}):
            c = Config()
            assert c.chat_model == ref


class TestOcrLanguage:
    def test_defaults_to_english(self, tmp_path):
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            assert Config().ocr_language == ["eng"]

    def test_env_plus_separated(self, tmp_path):
        env = clean_env(tmp_path) | {"LILBEE_OCR_LANGUAGE": "eng+deu"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().ocr_language == ["eng", "deu"]

    def test_env_comma_separated(self, tmp_path):
        env = clean_env(tmp_path) | {"LILBEE_OCR_LANGUAGE": "deu, fra"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().ocr_language == ["deu", "fra"]

    def test_direct_list(self):
        assert Config(ocr_language=["spa"]).ocr_language == ["spa"]

    def test_persisted_newline_form_round_trips(self):
        """app.settings joins list values with '\\n' before writing config.toml;
        the validator must split on it so a multi-language value reloads intact."""
        persisted = "\n".join(["eng", "deu"])
        assert Config(ocr_language=persisted).ocr_language == ["eng", "deu"]

    def test_empty_list_falls_back_to_english(self):
        assert Config(ocr_language=[]).ocr_language == ["eng"]

    def test_blank_string_falls_back_to_english(self):
        assert Config(ocr_language="").ocr_language == ["eng"]

    def test_blank_entries_are_dropped(self):
        assert Config(ocr_language=["", "eng", "  "]).ocr_language == ["eng"]

    @pytest.mark.parametrize("code", ["en", "eng", "chi_sim", "jpn_vert", "aze_cyrl"])
    def test_accepts_tesseract_language_codes(self, code):
        assert Config(ocr_language=[code]).ocr_language == [code]

    @pytest.mark.parametrize("value", ["1 lines", "eng+1 lines", ["eng", "English"], "e"])
    def test_rejects_values_that_are_not_language_codes(self, value):
        """A settings-screen summary once landed here; xberg then refused every ingest."""
        with pytest.raises(ValueError, match="language code"):
            Config(ocr_language=value)

    @pytest.mark.parametrize(
        "value",
        [5, 1.5, True, datetime.date(2026, 1, 1), {"eng": 1}, ["eng", 5], ["eng", None], [["eng"]]],
        ids=["int", "float", "bool", "date", "table", "int-item", "none-item", "nested-list"],
    )
    def test_rejects_non_string_values_with_a_validation_error(self, value):
        """A non-string value gets the refusal any bad code gets, never a TypeError."""
        with pytest.raises(ValidationError, match="ocr_language"):
            Config(ocr_language=value)

    def test_chat_mode_defaults_to_search_when_none_or_empty(self):
        """The validator coerces None / "" to 'search' so old configs round-trip."""
        from lilbee.core.config.model import Config as ConfigCls

        assert ConfigCls._normalize_chat_mode(None) == "search"
        assert ConfigCls._normalize_chat_mode("") == "search"

    def test_chat_mode_rejects_unknown_value(self):
        from lilbee.core.config.model import Config as ConfigCls

        with pytest.raises(ValueError, match="chat_mode must be"):
            ConfigCls._normalize_chat_mode("rag")

    @pytest.mark.parametrize(
        ("given", "expected"),
        [("search", "search"), ("SEARCH", "search"), ("  Search ", "search"), ("CHAT", "chat")],
    )
    def test_chat_mode_normalizes_case_and_padding(self, given, expected):
        """Every casing and padding the field accepted before is still accepted."""
        assert Config(chat_mode=given).chat_mode == expected

    def test_embedding_model_override(self):
        ref = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"
        with mock.patch.dict(os.environ, {"LILBEE_EMBEDDING_MODEL": ref}):
            c = Config()
            assert c.embedding_model == ref

    def test_bare_name_tag_rejected_on_assignment(self):
        """Bare ``name:tag`` strings are not accepted by the cfg validator."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="must be a HuggingFace ref"):
            cfg.chat_model = "qwen3:0.6b"

    def test_normalize_model_tag_empty_string_passthrough(self):
        """The validator's empty-string guard returns immediately."""
        cfg.vision_model = ""
        assert cfg.vision_model == ""

    def test_normalize_model_tag_blank_clears_role(self):
        """A blank ref normalizes to empty: the role is unconfigured, not invalid."""
        original_chat, original_embed = cfg.chat_model, cfg.embedding_model
        try:
            cfg.chat_model = "   "
            cfg.embedding_model = "\t"
            assert cfg.chat_model == ""
            assert cfg.embedding_model == ""
        finally:
            cfg.chat_model = original_chat or ""
            cfg.embedding_model = original_embed or ""

    def test_fusion_config_fields_enforce_their_bounds(self):
        """The new fusion/expansion knobs reject out-of-range values, so a bad
        config surfaces at assignment instead of silently mis-weighting fusion."""
        from pydantic import ValidationError

        for field, bad in [
            ("lexical_fusion_weight", 1.5),
            ("lexical_fusion_weight", -0.1),
            ("adaptive_fusion_margin", 2.5),
            ("adaptive_fusion_margin", -0.1),
            ("title_search_weight", 1.5),
            ("title_search_weight", -0.1),
            ("neighbor_expansion", -1),
            ("neighbor_expansion", 101),  # upper bound guards against a token-count misread
        ]:
            with pytest.raises(ValidationError):
                setattr(cfg, field, bad)

    def test_a_retry_count_above_the_crawler_limit_is_accepted(self):
        original = cfg.crawl_retry_max_attempts
        try:
            cfg.crawl_retry_max_attempts = 50
            assert cfg.crawl_retry_max_attempts == 50
        finally:
            cfg.crawl_retry_max_attempts = original

    def test_a_retry_count_above_the_crawler_limit_loads_from_the_environment(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CRAWL_RETRY_MAX_ATTEMPTS"] = "25"
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_retry_max_attempts == 25

    def test_embedding_dim_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_EMBEDDING_DIM": "1024"}):
            c = Config()
            assert c.embedding_dim == 1024

    def test_chunk_size_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_CHUNK_SIZE": "256"}):
            c = Config()
            assert c.chunk_size == 256

    def test_chunk_size_below_minimum_rejected(self):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            cfg.chunk_size = 5

    def test_chunk_overlap_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_CHUNK_OVERLAP": "50"}):
            c = Config()
            assert c.chunk_overlap == 50

    def test_top_k_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_TOP_K": "20"}):
            c = Config()
            assert c.top_k == 20

    def test_max_embed_chars_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_MAX_EMBED_CHARS": "3000"}):
            c = Config()
            assert c.max_embed_chars == 3000

    def test_max_distance_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_MAX_DISTANCE": "1.5"}):
            c = Config()
            assert c.max_distance == 1.5

    def test_rag_system_prompt_override(self):
        with mock.patch.dict(os.environ, {"LILBEE_RAG_SYSTEM_PROMPT": "You are a pirate."}):
            c = Config()
            assert c.rag_system_prompt == "You are a pirate."


class TestForceOcrPages:
    def test_defaults_to_no_pages(self, tmp_path):
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            assert Config().force_ocr_pages == []

    def test_env_comma_separated(self, tmp_path):
        env = clean_env(tmp_path) | {"LILBEE_FORCE_OCR_PAGES": "1,3"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().force_ocr_pages == [1, 3]

    def test_direct_list(self):
        assert Config(force_ocr_pages=[2, 5]).force_ocr_pages == [2, 5]

    def test_persisted_newline_form_is_sorted_and_deduplicated(self):
        """app.settings joins list values with '\n' before writing config.toml."""
        assert Config(force_ocr_pages="3\n1\n3").force_ocr_pages == [1, 3]

    @pytest.mark.parametrize("value", [["1,3"], ["3", "1,3"]])
    def test_comma_separated_items_inside_a_list_are_split(self, value):
        assert Config(force_ocr_pages=value).force_ocr_pages == [1, 3]

    def test_a_bare_int_is_one_page(self):
        assert Config(force_ocr_pages=3).force_ocr_pages == [3]

    def test_a_bare_zero_is_rejected(self):
        with pytest.raises(ValueError, match="page numbers start at 1"):
            Config(force_ocr_pages=0)

    @pytest.mark.parametrize("value", [{"page": 1}, 1.5, True])
    def test_a_bare_non_page_value_is_rejected(self, value):
        with pytest.raises(ValueError, match="not a page number"):
            Config(force_ocr_pages=value)

    def test_string_items_from_the_list_editor_are_parsed(self):
        assert Config(force_ocr_pages=["4", " 2 "]).force_ocr_pages == [2, 4]

    def test_blank_string_is_no_pages(self):
        assert Config(force_ocr_pages="").force_ocr_pages == []

    @pytest.mark.parametrize("value", [[0], "-2", "1,0"])
    def test_rejects_pages_below_one(self, value):
        with pytest.raises(ValueError, match="page numbers start at 1"):
            Config(force_ocr_pages=value)

    @pytest.mark.parametrize("value", ["1,x", ["two"], [1.5], [True]])
    def test_rejects_values_that_are_not_page_numbers(self, value):
        with pytest.raises(ValueError, match="not a page number"):
            Config(force_ocr_pages=value)


class TestOcrStrategy:
    def test_defaults_to_auto(self, tmp_path):
        from lilbee.core.config.enums import OcrPageStrategy

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            config = Config()
        assert config.ocr_strategy is OcrPageStrategy.AUTO
        assert config.ocr_scan_confidence == 0.7

    def test_env_selects_scanned_pages(self, tmp_path):
        from lilbee.core.config.enums import OcrPageStrategy

        env = clean_env(tmp_path) | {
            "LILBEE_OCR_STRATEGY": "scanned_pages",
            "LILBEE_OCR_SCAN_CONFIDENCE": "0.5",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = Config()
        assert config.ocr_strategy is OcrPageStrategy.SCANNED_PAGES
        assert config.ocr_scan_confidence == 0.5

    def test_rejects_an_unknown_strategy(self):
        with pytest.raises(ValueError):
            Config(ocr_strategy="every_page")

    @pytest.mark.parametrize("value", [-0.1, 1.5])
    def test_rejects_a_confidence_outside_zero_to_one(self, value):
        with pytest.raises(ValueError):
            Config(ocr_scan_confidence=value)


class TestTomlConfigFile:
    def test_config_construction_equals_resolver_per_field(self, tmp_path):
        from lilbee.core.config.resolve import (
            ROOT_DERIVED_FIELDS,
            read_layers,
            resolve_all,
        )

        (tmp_path / "config.toml").write_text(
            'top_k = 7\nchunk_size = 900\n[profile]\nname = "x"\n[profile.values]\n'
            "top_k = 3\nchunk_overlap = 50\nrerank_min_score = 0.7\n",
            encoding="utf-8",
        )
        env = clean_env(tmp_path)
        env["LILBEE_CHUNK_SIZE"] = "1024"
        with mock.patch.dict(os.environ, env, clear=True):
            built = Config()
            resolved = resolve_all(read_layers(tmp_path))
        probe = Config.model_validate({k: v.value for k, v in resolved.items()})
        keys = sorted(set(Config.model_fields) - ROOT_DERIVED_FIELDS)
        assert len(keys) > 100
        assert {k for k in keys if getattr(built, k) != getattr(probe, k)} == set()
        assert (built.top_k, built.chunk_size, built.chunk_overlap) == (7, 1024, 50)
        assert built.rerank_min_score == 0.7
        assert built.top_p is None

    def test_toml_values_loaded(self, tmp_path):
        ref = "ollama/my-saved-model:latest"
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(f'chat_model = "{ref}"\n')
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.chat_model == ref

    def test_env_var_overrides_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text('chat_model = "ollama/toml-model:latest"\n')
        env_ref = "ollama/env-model:latest"
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        env["LILBEE_CHAT_MODEL"] = env_ref
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.chat_model == env_ref

    def test_no_toml_uses_defaults(self, tmp_path):
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.chat_model == ""

    def test_corrupt_toml_uses_defaults(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("this is not valid TOML [[[")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.chat_model == ""

    def test_embedding_model_from_toml(self, tmp_path):
        ref = "ollama/my-embed:latest"
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(f'embedding_model = "{ref}"\n')
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.embedding_model == ref

    def test_temperature_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("temperature = 0.5\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.temperature == 0.5

    def test_env_var_overrides_toml_for_temperature(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("temperature = 0.5\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        env["LILBEE_TEMPERATURE"] = "0.9"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.temperature == 0.9

    def test_rag_system_prompt_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text('rag_system_prompt = "You are a pirate."\n')
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.rag_system_prompt == "You are a pirate."

    def test_env_var_overrides_toml_for_rag_system_prompt(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text('rag_system_prompt = "Be verbose."\n')
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        env["LILBEE_RAG_SYSTEM_PROMPT"] = "Be brief."
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.rag_system_prompt == "Be brief."

    def test_ocr_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text('ocr = "off"\n', encoding="utf-8")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.ocr is OcrMode.OFF

    def test_list_field_from_toml_stays_a_list(self, tmp_path):
        """A TOML array maps to a native list, not its stringified repr."""
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            'cors_origins = ["https://a.example", "https://b.example"]\n'
            'crawl_exclude_patterns = [".*/private/.*"]\n'
            'crawl_browser_extra_args = ["--disable-gpu", "--no-sandbox"]\n'
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.cors_origins == ["https://a.example", "https://b.example"]
            assert c.crawl_exclude_patterns == [".*/private/.*"]
            assert c.crawl_browser_extra_args == ["--disable-gpu", "--no-sandbox"]

    def test_empty_string_scalar_in_toml_falls_back_to_default(self, tmp_path):
        """Legacy '' sentinel (set_setting wrote it for None) is dropped, not coerced."""
        toml_path = tmp_path / "config.toml"
        toml_path.write_text('chat_model = ""\n')
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.chat_model == ""

    def test_top_p_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("top_p = 0.9\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.top_p == 0.9

    def test_top_k_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("top_k = 20\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.top_k == 20

    def test_top_k_sampling_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("top_k_sampling = 40\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.top_k_sampling == 40

    def test_repeat_penalty_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("repeat_penalty = 1.2\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.repeat_penalty == 1.2

    def test_repeat_penalty_defaults_to_unset(self, tmp_path):
        """Fresh Config sends no repeat_penalty, so the model file or the engine decides."""
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.repeat_penalty is None

    def test_theme_defaults_to_rose_pine(self, tmp_path):
        """Fresh Config opens in rose-pine; the muted palette is the agreed default.

        Regression guard: the TUI fallback in app.py uses rose-pine, but
        cfg.theme is always populated, so the fallback never fires. The
        config-side default has to match or fresh installs see gruvbox.
        """
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.theme == "rose-pine"

    def test_theme_default_matches_app_fallback(self, tmp_path):
        """The Config default and the TUI fallback constant must agree.

        If they drift, the visible default and the documented default
        diverge, which is how bb-akqw-style regressions sneak in.
        """
        from lilbee.cli.tui.app import _DEFAULT_THEME

        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.theme == _DEFAULT_THEME

    def test_num_ctx_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("num_ctx = 4096\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.num_ctx == 4096

    def test_seed_from_toml(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("seed = 123\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.seed == 123


class TestOcrModeConfig:
    def test_default_is_auto(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            assert Config().ocr is OcrMode.AUTO

    @pytest.mark.parametrize("raw", ["auto", "all", "off"])
    def test_from_env(self, tmp_path, raw) -> None:
        with mock.patch.dict(os.environ, {**clean_env(tmp_path), "LILBEE_OCR": raw}, clear=True):
            assert Config().ocr is OcrMode(raw)

    def test_unknown_mode_is_refused(self, tmp_path) -> None:
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            pytest.raises(ValidationError, match="'auto', 'all' or 'off'"),
        ):
            Config(ocr="some")


class TestPlacementFromConfigToml:
    """A saved placement the parser now refuses loads as auto and says why."""

    def test_a_saved_vision_placement_with_stacked_replicas_loads_as_auto_with_a_warning(
        self, tmp_path, caplog
    ):
        (tmp_path / "config.toml").write_text(
            'placement = \'{"vision": {"devices": [0], "replicas": 2}}\'\n', encoding="utf-8"
        )
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level("WARNING"),
        ):
            loaded = Config()
        assert loaded.placement is None
        assert "placement" in caplog.text
        assert "vision: replicas 2 would put 2 servers on card(s) [0]" in caplog.text
        assert "placement uses its default" in caplog.text


class TestOcrFromConfigToml:
    """A config.toml sets ocr through the ocr key alone."""

    @staticmethod
    def _load(tmp_path, toml: str, **env: str) -> Config:
        (tmp_path / "config.toml").write_text(toml, encoding="utf-8")
        with mock.patch.dict(os.environ, {**clean_env(tmp_path), **env}, clear=True):
            return Config()

    def test_an_invalid_ocr_uses_the_default(self, tmp_path, caplog):
        with caplog.at_level("WARNING"):
            loaded = self._load(tmp_path, 'ocr = "OFF"\n')
        assert loaded.ocr is OcrMode.AUTO
        assert "config.toml: ocr = 'OFF' is not one of auto, all, off; ocr uses its default" in (
            caplog.text
        )

    def test_an_unknown_key_is_ignored(self, tmp_path, caplog):
        with caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"):
            loaded = self._load(tmp_path, "force_ocr = true\ntop_k = 7\n")
        assert (loaded.ocr, loaded.top_k) == (OcrMode.AUTO, 7)
        assert caplog.records == []

    def test_a_removed_token_sizing_key_is_ignored_with_a_warning(self, tmp_path, caplog):
        with caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"):
            loaded = self._load(tmp_path, "token_sizing = true\ntop_k = 7\n")
        assert loaded.top_k == 7
        assert not hasattr(loaded, "token_sizing")
        assert [r.getMessage() for r in caplog.records] == [
            "config.toml: token_sizing is not a setting and is ignored; "
            "chunk_size always counts the embedding model's tokens"
        ]

    def test_a_removed_token_sizing_variable_is_ignored_with_a_warning(self, tmp_path, caplog):
        with caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"):
            loaded = self._load(tmp_path, "top_k = 7\n", LILBEE_TOKEN_SIZING="true")
        assert loaded.top_k == 7
        assert [r.getMessage() for r in caplog.records] == [
            "LILBEE_TOKEN_SIZING is not a setting and is ignored; "
            "chunk_size always counts the embedding model's tokens"
        ]

    def test_a_removed_choose_engine_key_is_ignored_with_a_warning(self, tmp_path, caplog):
        with caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"):
            loaded = self._load(tmp_path, "choose_engine_on_pick = false\ntop_k = 7\n")
        assert loaded.top_k == 7
        assert not hasattr(loaded, "choose_engine_on_pick")
        assert [r.getMessage() for r in caplog.records] == [
            "config.toml: choose_engine_on_pick is not a setting and is ignored; "
            "press e on a model in the model picker to change its engine"
        ]


class TestFlashAttentionConfig:
    def test_default_is_none(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.flash_attention is None

    def test_bool_true_passes_through(self) -> None:
        """A bool already in the right type bypasses string parsing."""
        with mock.patch.dict(os.environ, {"LILBEE_FLASH_ATTENTION": "true"}):
            c = Config()
            assert c.flash_attention is True

    def test_an_invalid_string_warns_and_means_auto(self, tmp_path) -> None:
        built, warnings = _build_with(tmp_path, "", LILBEE_FLASH_ATTENTION="maybe?")
        assert built.flash_attention is None
        assert warnings == (
            "LILBEE_FLASH_ATTENTION = 'maybe?' is refused (use true, false or auto); "
            "flash_attention uses its default",
        )

    def test_assignment_with_bool(self, tmp_path) -> None:
        """Validator on assignment accepts bool inputs verbatim."""
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            c.flash_attention = True
            assert c.flash_attention is True

    @pytest.mark.parametrize("bad", [0, 2, 1.9, 2.0, [], [1], ["a"], {}, {"a": 1}])
    def test_flash_attention_refuses_a_number_or_a_list(self, bad) -> None:
        with pytest.raises(ValidationError, match="use true, false or auto"):
            Config(flash_attention=bad)
        assert refusal_sentence("flash_attention", bad).startswith("flash_attention = ")


class TestNGpuLayersConfig:
    def test_default_is_none(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.n_gpu_layers is None

    def test_cpu_alias_means_zero(self, tmp_path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_N_GPU_LAYERS": "cpu"}
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.n_gpu_layers == 0

    def test_explicit_int_string(self, tmp_path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_N_GPU_LAYERS": "12"}
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.n_gpu_layers == 12

    def test_an_invalid_string_warns_and_means_auto(self, tmp_path) -> None:
        built, warnings = _build_with(tmp_path, "", LILBEE_N_GPU_LAYERS="all")
        assert built.n_gpu_layers is None
        assert warnings == (
            "LILBEE_N_GPU_LAYERS = 'all' is refused (use a whole number, cpu or auto); "
            "n_gpu_layers uses its default",
        )

    def test_assignment_with_int(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            c.n_gpu_layers = 4
            assert c.n_gpu_layers == 4

    def test_assignment_with_float_coerces(self, tmp_path) -> None:
        """Non-string non-None values fall through to int(v)."""
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            c.n_gpu_layers = 3.0  # type: ignore[assignment]
            assert c.n_gpu_layers == 3

    @pytest.mark.parametrize(
        "value",
        [[1], {"a": 1}, datetime.date(2026, 1, 1)],
        ids=["list", "table", "date"],
    )
    def test_non_number_value_is_a_validation_error(self, value) -> None:
        """A value that is no number gets a refusal, never a TypeError from int()."""
        with pytest.raises(ValidationError, match="n_gpu_layers"):
            Config(n_gpu_layers=value)


class TestGpuDevicesConfig:
    def test_default_is_none(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.gpu_devices is None

    def test_single_index_from_env(self, tmp_path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_GPU_DEVICES": "0"}
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.gpu_devices == "0"

    def test_multi_index_from_env(self, tmp_path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_GPU_DEVICES": " 0, 1 "}
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.gpu_devices == "0,1"

    def test_all_alias_means_none(self, tmp_path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_GPU_DEVICES": "all"}
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.gpu_devices is None

    def test_a_non_numeric_index_warns_and_means_auto(self, tmp_path) -> None:
        built, warnings = _build_with(tmp_path, "", LILBEE_GPU_DEVICES="rtx-4060")
        assert built.gpu_devices is None
        assert warnings == (
            "LILBEE_GPU_DEVICES = 'rtx-4060' is refused "
            "(use GPU indexes separated by commas, or auto); gpu_devices uses its default",
        )

    def test_only_separators_falls_back_to_none(self, tmp_path) -> None:
        """A string that splits into zero parts ('  ,  ,') normalizes to None."""
        env = {**clean_env(tmp_path), "LILBEE_GPU_DEVICES": " , ,"}
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.gpu_devices is None

    def test_non_string_input_coerces_to_str(self, tmp_path) -> None:
        """Direct assignment with a non-string value falls through to str(v)."""
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            c.gpu_devices = 0  # type: ignore[assignment]
            assert c.gpu_devices == "0"


class TestSemanticChunkingConfig:
    def test_default_is_false(self, tmp_path) -> None:
        """Semantic chunking is opt-in: default False, enabled via env/config."""
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.semantic_chunking is False

    def test_true_from_env(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "true"}):
            c = Config()
            assert c.semantic_chunking is True

    def test_false_from_env(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "false"}):
            c = Config()
            assert c.semantic_chunking is False

    def test_yes_no_variants(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "yes"}):
            assert Config().semantic_chunking is True
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "no"}):
            assert Config().semantic_chunking is False

    def test_numeric_variants(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "1"}):
            assert Config().semantic_chunking is True
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "0"}):
            assert Config().semantic_chunking is False

    def test_case_insensitive(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_SEMANTIC_CHUNKING": "FALSE"}):
            assert Config().semantic_chunking is False

    def test_an_invalid_string_warns_and_means_off(self, tmp_path) -> None:
        built, warnings = _build_with(tmp_path, "", LILBEE_SEMANTIC_CHUNKING="banana")
        assert built.semantic_chunking is False
        assert warnings == (
            "LILBEE_SEMANTIC_CHUNKING = 'banana' is refused (use true or false); "
            "semantic_chunking uses its default",
        )

    @pytest.mark.parametrize(
        ("key", "bad", "stored", "reason"),
        [
            ("flash_attention", '"maybe"', None, "is refused (use true, false or auto)"),
            ("n_gpu_layers", '"lots"', None, "is refused (use a whole number, cpu or auto)"),
            (
                "gpu_devices",
                '"a,b"',
                None,
                "is refused (use GPU indexes separated by commas, or auto)",
            ),
            ("semantic_chunking", '"flase"', False, "is refused (use true or false)"),
        ],
    )
    def test_config_toml_drops_the_bad_value_alone_and_names_no_variable(
        self, tmp_path, key, bad, stored, reason
    ) -> None:
        built, warnings = _build_with(tmp_path, f"{key} = {bad}\ntop_k = 7\n")
        assert (getattr(built, key), built.top_k) == (stored, 7)
        assert warnings == (f"config.toml: {key} = {bad[1:-1]!r} {reason}; {key} uses its default",)

    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_config_toml_with_an_unparseable_server_address_loads_and_names_it(
        self, tmp_path, key
    ) -> None:
        built, warnings = _build_with(tmp_path, f'{key} = "http://ollama:abc"\ntop_k = 7\n')
        assert (getattr(built, key), built.top_k) == ("", 7)
        assert len(warnings) == 1
        assert key in warnings[0]

    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_the_load_warning_for_a_server_address_keeps_its_credentials_out(
        self, tmp_path, key
    ) -> None:
        _, warnings = _build_with(tmp_path, f'{key} = "{_SECRET_ADDRESS}"\n')
        assert len(warnings) == 1
        assert "s3cret" not in warnings[0]
        assert warnings[0].count("is not a valid web address") == 1

    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_a_bad_server_address_variable_is_refused_by_name_without_its_value(
        self, tmp_path, key
    ) -> None:
        variable = f"LILBEE_{key.upper()}"
        env = {**clean_env(tmp_path), variable: _SECRET_ADDRESS}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            pytest.raises(RefusedVariableError) as refused,
        ):
            Config()
        assert variable in str(refused.value)
        assert "s3cret" not in str(refused.value)

    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_the_stored_server_address_is_the_one_that_was_checked(self, key) -> None:
        assert getattr(Config(**{key: "  http://h:1/  "}), key) == "http://h:1"

    @pytest.mark.parametrize(
        ("key", "default"),
        [
            ("ollama_base_url", "http://localhost:11434"),
            ("lm_studio_base_url", "http://localhost:1234/v1"),
        ],
    )
    def test_the_refusal_example_is_the_default_of_the_refused_setting(self, key, default) -> None:
        with pytest.raises(ValidationError) as refused:
            Config(**{key: "http://ollama:abc"})
        text = str(refused.value)
        assert f"for example {default}" in text
        assert "with a scheme and a host," in text
        assert "host and port" not in text

    @pytest.mark.parametrize(
        "address",
        [
            "http://localhost:11434",
            "https://ollama.example.com",
            "http://my-host:9000/v1",
            "http://localhost:1234/v1/",
            "http://[::1]:11434",
            "",
        ],
    )
    @pytest.mark.parametrize("key", ["ollama_base_url", "lm_studio_base_url"])
    def test_a_usable_server_address_is_kept(self, key, address) -> None:
        assert getattr(Config(**{key: address}), key) == address.rstrip("/")

    @pytest.mark.parametrize(
        ("key", "bad"),
        [
            ("flash_attention", "maybe"),
            ("n_gpu_layers", "lots"),
            ("gpu_devices", "a,b"),
            ("semantic_chunking", "flase"),
        ],
    )
    def test_an_assignment_of_the_bad_value_is_refused(self, tmp_path, key, bad) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            built = Config()
        before = getattr(built, key)
        with pytest.raises(ValidationError, match="use "):
            setattr(built, key, bad)
        assert getattr(built, key) == before

    @pytest.mark.parametrize("bad", [0, 2, 1.9, 2.0, [], [1], ["a"], {}, {"a": 1}])
    def test_semantic_chunking_refuses_a_number_or_a_list(self, bad) -> None:
        with pytest.raises(ValidationError, match="use true or false"):
            Config(semantic_chunking=bad)
        assert refusal_sentence("semantic_chunking", bad).startswith("semantic_chunking = ")

    def test_semantic_chunking_none_reads_as_off(self) -> None:
        assert Config(semantic_chunking=None).semantic_chunking is False  # type: ignore[arg-type]


class TestSoftFieldWarningNamesItsRealSource:
    """A warn-and-fall-back Config field names where the bad value actually came from."""

    def test_env_source_names_the_env_var(self, tmp_path, caplog) -> None:
        env = {**clean_env(tmp_path), "LILBEE_N_GPU_LAYERS": "not-a-number"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            caplog.at_level(logging.WARNING, logger="lilbee.core.config"),
        ):
            c = Config()
        assert c.n_gpu_layers is None
        messages = [rec.message for rec in caplog.records]
        assert any(env_var_name("n_gpu_layers") in m for m in messages)

    def test_config_toml_source_names_the_file_not_the_env_var(self, tmp_path, caplog) -> None:
        (tmp_path / "config.toml").write_text('n_gpu_layers = "not-a-number"\n', encoding="utf-8")
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level(logging.WARNING, logger="lilbee.core.config"),
        ):
            c = Config()
        assert c.n_gpu_layers is None
        messages = [rec.message for rec in caplog.records]
        assert any("config.toml" in m for m in messages)
        assert not any(env_var_name("n_gpu_layers") in m for m in messages)

    def test_profile_source_names_the_profile_not_the_env_var(self, tmp_path, caplog) -> None:
        (tmp_path / "config.toml").write_text(
            '[profile]\nname = "my-profile"\n\n[profile.values]\nsemantic_chunking = "maybe"\n',
            encoding="utf-8",
        )
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level(logging.WARNING, logger="lilbee.core.config"),
        ):
            c = Config()
        assert c.semantic_chunking is False
        messages = [rec.message for rec in caplog.records]
        assert any("my-profile" in m for m in messages)
        assert not any(env_var_name("semantic_chunking") in m for m in messages)

    def test_profile_source_with_no_name_uses_the_generic_phrase(self, tmp_path, caplog) -> None:
        """A hand-edited [profile] table with values but no name key still says something."""
        (tmp_path / "config.toml").write_text(
            '[profile]\n\n[profile.values]\nsemantic_chunking = "maybe"\n', encoding="utf-8"
        )
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level(logging.WARNING, logger="lilbee.core.config"),
        ):
            c = Config()
        assert c.semantic_chunking is False
        messages = [rec.message for rec in caplog.records]
        assert any("the applied profile" in m for m in messages)


class TestResolveDefaultsValidator:
    def test_non_dict_input_passes_through(self) -> None:
        """The before-validator hands non-dict input straight back; pydantic
        then rejects it as not a valid model."""
        from pydantic import ValidationError

        from lilbee.core.config import Config

        with pytest.raises(ValidationError, match="valid dict"):
            Config.model_validate(["not", "a", "dict"])

    def test_from_toml(self, tmp_path) -> None:
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("semantic_chunking = false\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().semantic_chunking is False

    def test_env_overrides_toml(self, tmp_path) -> None:
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("semantic_chunking = false\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        env["LILBEE_SEMANTIC_CHUNKING"] = "true"
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().semantic_chunking is True

    def test_data_root_env_var_is_coerced_to_path(self, tmp_path) -> None:
        """LILBEE_DATA_ROOT sets the data_root field directly as a string;
        deriving the child paths from it must not raise on str / str."""
        env = clean_env()
        env["LILBEE_DATA_ROOT"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.data_root == tmp_path
            assert c.documents_dir == tmp_path / "documents"
            assert c.data_dir == tmp_path / "data"


class TestTopicThresholdConfig:
    def test_default_is_0_75(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.topic_threshold == pytest.approx(0.75)

    def test_from_env(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_TOPIC_THRESHOLD": "0.5"}):
            assert Config().topic_threshold == pytest.approx(0.5)

    def test_accepts_boundaries(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_TOPIC_THRESHOLD": "0.0"}):
            assert Config().topic_threshold == 0.0
        with mock.patch.dict(os.environ, {"LILBEE_TOPIC_THRESHOLD": "1.0"}):
            assert Config().topic_threshold == 1.0

    def test_an_out_of_range_variable_is_refused(self) -> None:
        line = "LILBEE_TOPIC_THRESHOLD = '1.5' is not 1.0 or less"
        with (
            mock.patch.dict(os.environ, {"LILBEE_TOPIC_THRESHOLD": "1.5"}),
            pytest.raises(RefusedVariableError, match=f"^{re.escape(line)}$"),
        ):
            Config()

    def test_from_toml(self, tmp_path) -> None:
        toml_path = tmp_path / "config.toml"
        toml_path.write_text("topic_threshold = 0.42\n")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().topic_threshold == pytest.approx(0.42)


class TestParseBool:
    def test_truthy_values(self) -> None:
        from lilbee.core.config.parsing import parse_bool

        for truthy in ("true", "TRUE", "1", "yes", "  YES  "):
            assert parse_bool(truthy) is True

    def test_falsy_values(self) -> None:
        from lilbee.core.config.parsing import parse_bool

        for falsy in ("false", "FALSE", "0", "no", "  NO  "):
            assert parse_bool(falsy) is False

    def test_invalid_raises(self) -> None:
        from lilbee.core.config.parsing import parse_bool

        with pytest.raises(ValueError, match="Invalid boolean"):
            parse_bool("maybe")


class TestOcrTimeoutConfig:
    def test_default_is_300(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.ocr_timeout == 300.0

    def test_from_env(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_OCR_TIMEOUT": "60.5"}):
            c = Config()
            assert c.ocr_timeout == 60.5

    def test_zero_means_no_limit(self) -> None:
        with mock.patch.dict(os.environ, {"LILBEE_OCR_TIMEOUT": "0"}):
            c = Config()
            assert c.ocr_timeout == 0

    def test_an_invalid_variable_is_refused(self) -> None:
        line = "LILBEE_OCR_TIMEOUT = 'abc' is not a number"
        with (
            mock.patch.dict(os.environ, {"LILBEE_OCR_TIMEOUT": "abc"}),
            pytest.raises(RefusedVariableError, match=f"^{re.escape(line)}$"),
        ):
            Config()


class TestCorsOriginsConfig:
    def test_cors_origins_from_env(self) -> None:
        with mock.patch.dict(
            os.environ, {"LILBEE_CORS_ORIGINS": "app://obsidian.md,https://my-app.com"}
        ):
            c = Config()
            assert c.cors_origins == ["app://obsidian.md", "https://my-app.com"]

    def test_cors_origins_default_empty(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.cors_origins == []

    def test_cors_origins_list_passthrough(self) -> None:
        """List values pass through the validator unchanged."""
        cfg.cors_origins = ["https://a.com", "https://b.com"]
        assert cfg.cors_origins == ["https://a.com", "https://b.com"]


class TestCorsOriginRegexConfig:
    def test_cors_origin_regex_default_matches_obsidian_desktop(self, tmp_path) -> None:

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            pat = re.compile(c.cors_origin_regex)
            assert pat.fullmatch("app://obsidian.md")

    def test_cors_origin_regex_default_matches_capacitor_localhost(self, tmp_path) -> None:

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            pat = re.compile(c.cors_origin_regex)
            assert pat.fullmatch("capacitor://localhost")

    def test_cors_origin_regex_default_matches_http_localhost_any_port(self, tmp_path) -> None:

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            pat = re.compile(c.cors_origin_regex)
            assert pat.fullmatch("http://localhost")
            assert pat.fullmatch("http://localhost:3000")
            assert pat.fullmatch("http://localhost:7433")
            assert pat.fullmatch("https://localhost:8443")

    def test_cors_origin_regex_default_matches_loopback_ipv4(self, tmp_path) -> None:

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            pat = re.compile(c.cors_origin_regex)
            assert pat.fullmatch("http://127.0.0.1:7433")
            assert pat.fullmatch("https://127.0.0.1")

    def test_cors_origin_regex_default_matches_loopback_ipv6(self, tmp_path) -> None:

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            pat = re.compile(c.cors_origin_regex)
            assert pat.fullmatch("http://[::1]:7433")
            assert pat.fullmatch("https://[::1]")

    def test_cors_origin_regex_default_rejects_random_remote(self, tmp_path) -> None:

        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            pat = re.compile(c.cors_origin_regex)
            assert not pat.fullmatch("https://evil.example.com")
            assert not pat.fullmatch("http://not-localhost.example")
            assert not pat.fullmatch("app://some-other-app.md")

    def test_cors_origin_regex_from_env_overrides_default(self, tmp_path) -> None:
        env = clean_env(tmp_path)
        env["LILBEE_CORS_ORIGIN_REGEX"] = r"^https://only-this\.example$"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.cors_origin_regex == r"^https://only-this\.example$"

    def test_cors_origin_regex_from_env_match_nothing_disables_default(self, tmp_path) -> None:
        # Empty env vars are ignored by the settings resolver, so the documented opt-out is
        # to set a regex that matches nothing: e.g. ^$.
        env = clean_env(tmp_path)
        env["LILBEE_CORS_ORIGIN_REGEX"] = "^$"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.cors_origin_regex == "^$"

    def test_cors_origin_regex_default_compiles(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            re.compile(c.cors_origin_regex)

    def test_cors_origin_regex_default_equals_constant(self, tmp_path) -> None:
        with mock.patch.dict(os.environ, clean_env(tmp_path), clear=True):
            c = Config()
            assert c.cors_origin_regex == DEFAULT_CORS_ORIGIN_REGEX


class TestLocalDotLilbee:
    def test_local_lilbee_overrides_default(self, tmp_path):
        local = tmp_path / ".lilbee"
        local.mkdir()
        env = clean_env()
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("lilbee.core.system.find_local_root", return_value=local),
        ):
            c = Config()
            assert c.data_root == local
            assert c.documents_dir == local / "documents"
            assert c.lancedb_dir == local / "data" / "lancedb"

    def test_lilbee_data_takes_precedence_over_local(self, tmp_path):
        local = tmp_path / ".lilbee"
        local.mkdir()
        explicit = tmp_path / "explicit"
        with (
            mock.patch.dict(os.environ, {"LILBEE_DATA": str(explicit)}),
            mock.patch("lilbee.core.system.find_local_root", return_value=local),
        ):
            c = Config()
            assert c.data_root == explicit

    def test_no_local_uses_platform_default(self):
        env = clean_env()
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("lilbee.core.system.find_local_root", return_value=None),
        ):
            c = Config()
            assert c.data_root.name == "lilbee"
            assert c.data_root.name != ".lilbee"


class TestGenerationOptions:
    def test_empty_when_all_none(self):
        c = Config()
        c.temperature = None
        c.top_p = None
        c.top_k_sampling = None
        c.repeat_penalty = None
        c.num_ctx = None
        c.seed = None
        c.max_tokens = None
        assert c.generation_options() == {}

    def test_includes_set_values(self):
        c = Config()
        c.temperature = 0.3
        c.seed = 42
        c.top_p = None
        c.top_k_sampling = None
        c.repeat_penalty = None
        c.num_ctx = None
        c.max_tokens = None
        opts = c.generation_options()
        assert opts == {"temperature": 0.3, "seed": 42}

    def test_max_tokens_default_sends_no_cap(self):
        c = Config()
        assert c.max_tokens is None
        assert "num_predict" not in c.generation_options()

    def test_default_sends_no_sampling_keys(self):
        # A near-greedy 0.1 / 0.9 / 40 on every request kept a thinking model
        # thinking until the token cap; unset leaves sampling to the engine.
        opts = Config().generation_options()
        assert {"temperature", "top_p", "top_k"} & opts.keys() == set()

    def test_max_tokens_reaches_the_providers_as_num_predict(self):
        from lilbee.providers.base import filter_options, normalize_generation_options

        c = Config()
        c.max_tokens = 2048
        opts = c.generation_options()
        assert opts["num_predict"] == 2048
        assert "max_tokens" not in opts
        assert filter_options(opts)["num_predict"] == 2048
        assert normalize_generation_options(opts)["max_tokens"] == 2048

    def test_remaps_top_k_sampling(self):
        c = Config()
        c.temperature = None
        c.top_p = None
        c.top_k_sampling = 40
        c.repeat_penalty = None
        c.num_ctx = None
        c.seed = None
        c.max_tokens = None
        opts = c.generation_options()
        assert opts == {"top_k": 40}
        assert "top_k_sampling" not in opts

    def test_overrides_merge(self):
        c = Config()
        c.temperature = 0.5
        c.top_p = None
        c.top_k_sampling = None
        c.repeat_penalty = None
        c.num_ctx = None
        c.seed = None
        c.max_tokens = None
        opts = c.generation_options(temperature=0.9, num_ctx=4096)
        assert opts == {"temperature": 0.9, "num_ctx": 4096}

    def test_env_var_wiring(self):
        with mock.patch.dict(
            os.environ,
            {
                "LILBEE_TEMPERATURE": "0.3",
                "LILBEE_TOP_P": "0.95",
                "LILBEE_TOP_K_SAMPLING": "40",
                "LILBEE_REPEAT_PENALTY": "1.1",
                "LILBEE_NUM_CTX": "4096",
                "LILBEE_SEED": "123",
            },
        ):
            c = Config()
            assert c.temperature == 0.3
            assert c.top_p == 0.95
            assert c.top_k_sampling == 40
            assert c.repeat_penalty == 1.1
            assert c.num_ctx == 4096
            assert c.seed == 123


class TestIgnoreDirs:
    def test_default_ignore_dirs_contains_expected(self):
        c = Config()
        for name in ["node_modules", "__pycache__", "venv", "build", "dist"]:
            assert name in c.ignore_dirs

    def test_lilbee_ignore_dirs_env_adds_custom_entries(self):
        with mock.patch.dict(os.environ, {"LILBEE_IGNORE_DIRS": "output,generated"}):
            c = Config()
            assert "output" in c.ignore_dirs
            assert "generated" in c.ignore_dirs
            assert "node_modules" in c.ignore_dirs

    @pytest.mark.parametrize("value", [[["a"]], [{"a": 1}]], ids=["nested-list", "table"])
    def test_unhashable_entry_is_a_validation_error(self, value):
        """A list entry that cannot join a set gets a refusal, never a TypeError."""
        with pytest.raises(ValidationError, match="ignore_dirs"):
            Config(ignore_dirs=value)

    def test_lilbee_ignore_dirs_empty_string(self):
        env = clean_env()
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.ignore_dirs == DEFAULT_IGNORE_DIRS

    def test_lilbee_ignore_dirs_strips_whitespace(self):
        with mock.patch.dict(os.environ, {"LILBEE_IGNORE_DIRS": " foo , bar "}):
            c = Config()
            assert "foo" in c.ignore_dirs
            assert "bar" in c.ignore_dirs


class TestConceptAllowedEntTypes:
    """A3 entity-type filter: spaCy NER labels kept by the wiki extractor."""

    def test_default_includes_core_wiki_types(self):
        c = Config()
        for label in ("PERSON", "ORG", "GPE", "PRODUCT", "FAC", "EVENT"):
            assert label in c.concept_allowed_ent_types

    def test_default_excludes_quantitative_types(self):
        c = Config()
        for label in ("QUANTITY", "CARDINAL", "DATE", "TIME", "MONEY", "PERCENT"):
            assert label not in c.concept_allowed_ent_types

    def test_default_excludes_norp(self):
        """NORP surfaces are adjectival (Saturnian, American) and make poor
        page subjects; a corpus that wants them opts back in via the env
        override."""
        assert "NORP" not in Config().concept_allowed_ent_types

    def test_env_override_replaces_defaults(self):
        # Replace-semantics: narrowing the set should NOT re-union with
        # the defaults the way ``ignore_dirs`` does.
        with mock.patch.dict(os.environ, {"LILBEE_CONCEPT_ALLOWED_ENT_TYPES": "PERSON,ORG"}):
            c = Config()
            assert c.concept_allowed_ent_types == frozenset({"PERSON", "ORG"})

    def test_env_override_is_case_insensitive(self):
        with mock.patch.dict(os.environ, {"LILBEE_CONCEPT_ALLOWED_ENT_TYPES": "person,Org"}):
            c = Config()
            assert c.concept_allowed_ent_types == frozenset({"PERSON", "ORG"})

    def test_empty_env_falls_back_to_default(self):
        # Empty override should not silently deactivate the gate.
        env = clean_env()
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        env["LILBEE_CONCEPT_ALLOWED_ENT_TYPES"] = ""
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert "PERSON" in c.concept_allowed_ent_types

    @pytest.mark.parametrize("bad", [None, True, False, 0, 2, 1.9, 2.0, {}, {"a": 1}])
    def test_ent_types_refuses_a_scalar_or_a_table(self, bad):
        with pytest.raises(ValidationError, match="entity type names"):
            Config(concept_allowed_ent_types=bad)
        assert refusal_sentence("concept_allowed_ent_types", bad).startswith(
            "concept_allowed_ent_types = "
        )

    @pytest.mark.parametrize("bad", [[1], [None], ["PERSON", 2]])
    def test_ent_types_refuses_an_entry_that_is_not_text(self, bad):
        with pytest.raises(ValidationError, match="list of entity type names"):
            Config(concept_allowed_ent_types=bad)

    def test_an_empty_ent_types_list_keeps_the_default_set(self):
        assert "PERSON" in Config(concept_allowed_ent_types=[]).concept_allowed_ent_types


class TestEmptyStringValidation:
    def test_empty_model_roles_accepted(self, tmp_path):
        """Empty means "not configured" for both model roles, like vision_model."""
        c = Config(
            data_root=tmp_path,
            documents_dir=tmp_path / "docs",
            data_dir=tmp_path / "data",
            lancedb_dir=tmp_path / "data" / "lancedb",
            models_dir=tmp_path / "models",
            chat_model="",
            embedding_model="",
            embedding_dim=768,
            chunk_size=512,
            chunk_overlap=100,
            max_embed_chars=2000,
            top_k=10,
            max_distance=0.7,
            rag_system_prompt="You are helpful.",
            ignore_dirs=frozenset(),
        )
        assert c.chat_model == ""
        assert c.embedding_model == ""

    def test_empty_rag_system_prompt_rejected(self, tmp_path):
        with pytest.raises(ValidationError, match="at least 1 character"):
            Config(
                data_root=tmp_path,
                documents_dir=tmp_path / "docs",
                data_dir=tmp_path / "data",
                lancedb_dir=tmp_path / "data" / "lancedb",
                models_dir=tmp_path / "models",
                chat_model=_SAMPLE_CHAT_REF,
                embedding_model=_SAMPLE_EMBED_REF,
                embedding_dim=768,
                chunk_size=512,
                chunk_overlap=100,
                max_embed_chars=2000,
                top_k=10,
                max_distance=0.7,
                rag_system_prompt="",
                ignore_dirs=frozenset(),
            )


class TestBlankOptionalNumberInTheEnvironment:
    def test_blank_temperature_variable_uses_the_default(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_TEMPERATURE"] = ""
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
        assert c.temperature is None

    def test_whitespace_seed_variable_leaves_seed_unset(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_SEED"] = "   "
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
        assert c.seed is None


class TestIgnoreDirsFallback:
    @pytest.mark.parametrize("bad", [None, True, False, 0, 2, 1.9, 2.0, {}, {"a": 1}])
    def test_ignore_dirs_refuses_a_scalar_or_a_table(self, bad):
        with pytest.raises(ValidationError, match="list of directory names"):
            Config(ignore_dirs=bad)
        assert refusal_sentence("ignore_dirs", bad).startswith("ignore_dirs = ")

    def test_an_empty_ignore_dirs_list_keeps_the_default_set(self):
        assert Config(ignore_dirs=[]).ignore_dirs == DEFAULT_IGNORE_DIRS


# The first path segment of a site, as a whole segment: how each generic auth or shop name is
# anchored in the default exclude list.
_FIRST = r"^https?://[^/?#]+"
_END = r"(?:/|\?|#|$)"
# How each generated MediaWiki namespace pattern starts.
WIKI_NAMESPACE_START = "/wiki/(?:"
# Each default exclude pattern, with one address the pattern is in the list to exclude.
ADDRESS_FOR_EACH_DEFAULT_PATTERN = {
    r"/wp-admin/": "https://blog.example/wp-admin/options.php",
    r"/wp-login(\.php)?": "https://blog.example/wp-login.php",
    r"/wp-json/": "https://blog.example/wp-json/wp/v2/posts",
    r"/xmlrpc\.php": "https://blog.example/xmlrpc.php",
    r"/wp-cron\.php": "https://blog.example/wp-cron.php",
    r"/wp-includes/": "https://blog.example/wp-includes/js/jquery/jquery.js",
    r"/wp-content/uploads/": "https://blog.example/wp-content/uploads/2024/06/banner.png",
    r"\?p=\d+": "https://blog.example/?p=123",
    r"\?page_id=\d+": "https://blog.example/?page_id=45",
    r"\?cat=\d+": "https://blog.example/?cat=7",
    r"/elementor-\d+": "https://blog.example/elementor-1234/",
    r"\?elementor_library": "https://blog.example/?elementor_library=header",
    r"/page/\d+/?$": "https://blog.example/news/page/5/",
    r"\?paged?=\d+": "https://blog.example/?paged=3",
    r"/20\d{2}/\d{2}(/\d{2})?/?$": "https://blog.example/2024/06/15/",
    r"^https?://[^/?#]+/20\d{2}/?$": "https://blog.example/2024/",
    r"/tag/": "https://blog.example/tag/gardening/",
    r"/category/": "https://blog.example/category/growing/",
    r"/author/": "https://blog.example/author/tobias/",
    r"/archives?/?$": "https://blog.example/archive/",
    r"/comment-page-\d+": "https://blog.example/post/comment-page-2",
    r"/feed/?$": "https://blog.example/feed/",
    r"/feed/atom/?$": "https://blog.example/feed/atom/",
    r"/feed/rdf/?$": "https://blog.example/feed/rdf/",
    r"/comments/feed/?$": "https://blog.example/comments/feed/",
    r"/rss/?$": "https://blog.example/rss/",
    r"/amp/?$": "https://blog.example/article/amp/",
    r"\?amp=": "https://blog.example/article/?amp=1",
    r"\?print=": "https://blog.example/article/?print=1",
    r"/print/?$": "https://blog.example/article/print/",
    r"\?preview=": "https://blog.example/article/?preview=true",
    r"/attachment/": "https://blog.example/post/attachment/photo/",
    r"\?attachment_id=": "https://blog.example/?attachment_id=9",
    _FIRST + r"/login" + _END: "https://shop.example/login?next=/",
    _FIRST + r"/logout" + _END: "https://shop.example/logout",
    _FIRST + r"/register" + _END: "https://shop.example/register/",
    _FIRST + r"/signup" + _END: "https://shop.example/signup",
    _FIRST + r"/signin" + _END: "https://shop.example/signin",
    _FIRST + r"/account" + _END: "https://shop.example/account/addresses",
    _FIRST + r"/profile" + _END: "https://shop.example/profile/settings",
    _FIRST + r"/password-reset" + _END: "https://shop.example/password-reset",
    _FIRST + r"/forgot-password" + _END: "https://shop.example/forgot-password",
    r"/my-account/": "https://shop.example/my-account/orders/",
    _FIRST + r"/cart" + _END: "https://shop.example/cart/items",
    _FIRST + r"/checkout" + _END: "https://shop.example/checkout/step1",
    _FIRST + r"/wishlist" + _END: "https://shop.example/wishlist",
    _FIRST + r"/orders?" + _END: "http://shop.example:8080/order/1042",
    _FIRST + r"/compare" + _END: "https://shop.example/compare?ids=1,2",
    r"/products\.json": "https://shop.example/products.json",
    r"/collections/.+/products/.+\?page=": (
        "https://shop.example/collections/boots/products/alpine?page=2"
    ),
    r"/sitemap[^/]*\.xml": "https://blog.example/sitemap_index.xml",
    r"/robots\.txt": "https://blog.example/robots.txt",
    r"/humans\.txt": "https://blog.example/humans.txt",
    r"/favicon\.ico": "https://blog.example/favicon.ico",
    r"/\.well-known/": "https://blog.example/.well-known/security.txt",
    (
        r"\.(jpe?g|png|gif|webp|avif|svg|ico|pdf|docx?|xlsx?|pptx?|zip|tar|gz|mp3|mp4|webm|ogg"
        r"|ttf|woff2?|css|js|map|json|xml)(\?.*)?$"
    ): "https://blog.example/img/logo.png?v=3",
    r"/wiki/Main_Page$": "https://wiki.example/wiki/Main_Page",
    r"/w/index\.php": "https://wiki.example/w/index.php?title=Physics&action=history",
}
# The MediaWiki namespaces the default list skips, in list order, each with an address in English.
# A wiki in another language shows the namespace under its own name; the pattern holds both.
WIKI_NAMESPACE_ADDRESSES = (
    ("project", "https://wiki.example/wiki/Wikipedia:About"),
    ("portal", "https://wiki.example/wiki/Portal:Science"),
    ("special", "https://wiki.example/wiki/Special:RecentChanges"),
    ("category", "https://wiki.example/wiki/Category:Physics"),
    ("template", "https://wiki.example/wiki/Template:Infobox"),
    ("template talk", "https://wiki.example/wiki/Template_talk:Infobox"),
    ("talk", "https://wiki.example/wiki/Talk:Physics"),
    ("file", "https://wiki.example/wiki/File:Diagram.svg"),
    ("file talk", "https://wiki.example/wiki/File_talk:Diagram.svg"),
    ("user", "https://wiki.example/wiki/User:Example"),
    ("user talk", "https://wiki.example/wiki/User_talk:Example"),
)
# Addresses of special, talk, category, user, file, template and project pages on wikis in other
# languages, as the names appear on each wiki. The crawler matches the address with every
# character outside ASCII percent-encoded, so the test encodes it first.
LOCALIZED_WIKI_ADDRESSES = [
    "https://de.wiki.example/wiki/Spezial:Suche",
    "https://de.wiki.example/wiki/Diskussion:Physik",
    "https://de.wiki.example/wiki/Kategorie:Physik",
    "https://de.wiki.example/wiki/Benutzer:Beispiel",
    "https://de.wiki.example/wiki/Benutzer_Diskussion:Beispiel",
    "https://de.wiki.example/wiki/Datei:Bild.png",
    "https://de.wiki.example/wiki/Vorlage:Infobox",
    "https://fr.wiki.example/wiki/Spécial:Recherche",
    "https://fr.wiki.example/wiki/Sp%C3%A9cial:Recherche",
    "https://fr.wiki.example/wiki/Discussion:Physique",
    "https://fr.wiki.example/wiki/Catégorie:Physique",
    "https://fr.wiki.example/wiki/Cat%C3%A9gorie:Physique",
    "https://fr.wiki.example/wiki/Utilisateur:Exemple",
    "https://fr.wiki.example/wiki/Fichier:Schema.png",
    "https://fr.wiki.example/wiki/Modèle:Infobox",
    "https://fr.wiki.example/wiki/Wikipédia:Accueil",
    "https://es.wiki.example/wiki/Especial:Buscar",
    "https://es.wiki.example/wiki/Discusión:Física",
    "https://es.wiki.example/wiki/Categoría:Física",
    "https://it.wiki.example/wiki/Speciale:Ricerca",
    "https://it.wiki.example/wiki/Discussione:Fisica",
    "https://it.wiki.example/wiki/Categoria:Fisica",
    "https://pt.wiki.example/wiki/Especial:Pesquisar",
    "https://pt.wiki.example/wiki/Discussão:Física",
    "https://nl.wiki.example/wiki/Speciaal:Zoeken",
    "https://nl.wiki.example/wiki/Overleg:Natuurkunde",
    "https://pl.wiki.example/wiki/Specjalna:Szukaj",
    "https://pl.wiki.example/wiki/Dyskusja:Fizyka",
    "https://sv.wiki.example/wiki/Special:Sök",
    "https://tr.wiki.example/wiki/Özel:Ara",
    "https://tr.wiki.example/wiki/Tart%C4%B1%C5%9Fma:Fizik",
    "https://id.wiki.example/wiki/Istimewa:Pencarian",
    "https://id.wiki.example/wiki/Kategori:Fisika",
    "https://vi.wiki.example/wiki/Đặc_biệt:Tìm_kiếm",
    "https://ru.wiki.example/wiki/Служебная:Поиск",
    "https://ru.wiki.example/wiki/%D0%A1%D0%BB%D1%83%D0%B6%D0%B5%D0%B1%D0%BD%D0%B0%D1%8F:%D0%9F%D0%BE%D0%B8%D1%81%D0%BA",
    "https://ru.wiki.example/wiki/Обсуждение:Физика",
    "https://ru.wiki.example/wiki/Категория:Физика",
    "https://ru.wiki.example/wiki/Участник:Пример",
    "https://uk.wiki.example/wiki/Спеціальна:Пошук",
    "https://uk.wiki.example/wiki/Категорія:Фізика",
    "https://ja.wiki.example/wiki/特別:検索",
    "https://ja.wiki.example/wiki/%E7%89%B9%E5%88%A5:%E6%A4%9C%E7%B4%A2",
    "https://ja.wiki.example/wiki/ノート:物理学",
    "https://ja.wiki.example/wiki/Category:物理学",
    "https://zh.wiki.example/wiki/Special:搜索",
    "https://zh.wiki.example/wiki/Talk:物理学",
    "https://zh.wiki.example/wiki/分类:物理学",
    "https://ko.wiki.example/wiki/특수:검색",
    "https://ko.wiki.example/wiki/분류:물리학",
    "https://ar.wiki.example/wiki/خاص:بحث",
    "https://ar.wiki.example/wiki/نقاش:فيزياء",
    "https://ar.wiki.example/wiki/تصنيف:فيزياء",
    "https://fa.wiki.example/wiki/ویژه:جستجو",
    "https://cs.wiki.example/wiki/Speciální:Hledání",
    "https://hu.wiki.example/wiki/Speciális:Keresés",
    "https://fi.wiki.example/wiki/Toiminnot:Haku",
    "https://ca.wiki.example/wiki/Especial:Cerca",
    "https://ca.wiki.example/wiki/Viquipèdia:Portada",
    "https://no.wiki.example/wiki/Spesial:Søk",
]
# Article titles that hold a colon: the text before it is part of the title, so these are content.
ARTICLES_WITH_A_COLON = [
    "https://wiki.example/wiki/Re:Zero",
    "https://wiki.example/wiki/Star_Trek:_Voyager",
    "https://wiki.example/wiki/Mission:_Impossible",
    "https://wiki.example/wiki/2001:_A_Space_Odyssey",
    "https://wiki.example/wiki/CSI:_Miami",
    "https://wiki.example/wiki/Fate/Zero",
    "https://wiki.example/wiki/Mall:_Music_from_the_Motion_Picture",
    "https://wiki.example/wiki/Vita:_Life_in_a_Zone_of_Social_Abandonment",
    "https://de.wiki.example/wiki/Star_Trek:_Deep_Space_Nine",
    "https://fr.wiki.example/wiki/Mission:_Impossible_(film)",
    "https://ru.wiki.example/wiki/Хроники_Нарнии:_Лев,_колдунья_и_волшебный_шкаф",
    "https://ja.wiki.example/wiki/新世紀エヴァンゲリオン:_序",
    "https://wiki.example/wiki/Special_Forces",
    "https://wiki.example/wiki/Talk_(album)",
    "https://de.wiki.example/wiki/Spezialist",
    "https://de.wiki.example/wiki/Kategorie_(Philosophie)",
    "https://wiki.example/wiki/Diskussion",
    "https://de.wiki.example/wiki/Hilfe:Hauptseite",
    "https://fr.wiki.example/wiki/Aide:Accueil",
    "https://es.wiki.example/wiki/Ayuda:Contenidos",
]
# Paths of ordinary pages on documentation sites and wikis.
CONTENT_PATHS = [
    "/wiki/MediaWiki",
    "/wiki/Help:Formatting",
    "/wiki/Help:Links",
    "/wiki/Help:Tables",
    "/wiki/Help:Magic_words",
    "/wiki/Help:Editing_pages",
    "/wiki/Manual:Installation_guide",
    "/docs",
    "/docs/installation",
    "/docs/markdown-features/code-blocks",
    "/docs/versioning",
    "/docs/search",
    "/docs/front-matter/",
    "/docs/collections/",
    "/docs/permalinks/",
    "/docs/assets/",
    "/user-guide/writing-your-docs/",
    "/user-guide/deploying-your-docs/",
    "/dev-guide/plugins/",
    "/about/license/",
    "/en/master/usage/quickstart.html",
    "/en/master/usage/restructuredtext/directives.html",
    "/en/master/usage/extensions/autodoc.html",
    "/en/master/glossary.html",
    "/en/master/man/sphinx-build.html",
    "/v/order",
    "/v/layout",
    "/docs/payments/checkout",
    "/guides/login",
    "/api/account",
    "/wiki/2023",
    "/wiki/2024/",
    "/events/2023",
]


class TestDefaultCrawlExcludePatterns:
    """The out-of-the-box default exclude list blocks common noise without
    accidentally rejecting real content URLs."""

    def _matches_any(self, url: str) -> bool:
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        return any(re.search(p, url) for p in DEFAULT_CRAWL_EXCLUDE_PATTERNS)

    def test_every_pattern_compiles(self):
        """Every shipped default must be valid Python regex."""
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        for pattern in DEFAULT_CRAWL_EXCLUDE_PATTERNS:
            re.compile(pattern)

    def test_every_category_contributes(self):
        """Each per-category tuple appears in the master default list."""
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS
        from lilbee.core.config.defaults import (
            _ARCHIVE_EXCLUDE,
            _ATTACHMENT_EXCLUDE,
            _AUTH_EXCLUDE,
            _DUPLICATE_VIEW_EXCLUDE,
            _ECOMMERCE_EXCLUDE,
            _FEED_EXCLUDE,
            _META_EXCLUDE,
            _WP_EXCLUDE,
        )

        for category in (
            _WP_EXCLUDE,
            _ARCHIVE_EXCLUDE,
            _FEED_EXCLUDE,
            _DUPLICATE_VIEW_EXCLUDE,
            _ATTACHMENT_EXCLUDE,
            _AUTH_EXCLUDE,
            _ECOMMERCE_EXCLUDE,
            _META_EXCLUDE,
        ):
            assert len(category) >= 1
            for p in category:
                assert p in DEFAULT_CRAWL_EXCLUDE_PATTERNS

    def test_wordpress_noise_matches(self):
        for url in (
            "https://example.com/wp-admin/",
            "https://example.com/wp-login.php",
            "https://example.com/xmlrpc.php",
            "https://example.com/wp-json/wp/v2/posts",
            "https://example.com/wp-cron.php",
            "https://example.com/wp-includes/js/jquery/jquery.js",
            "https://example.com/wp-content/uploads/2024/06/banner.png",
            "https://example.com/?p=123",
            "https://example.com/?page_id=45",
            "https://example.com/?cat=7",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_archive_and_pagination_matches(self):
        for url in (
            "https://example.com/page/5/",
            "https://example.com/?paged=3",
            "https://example.com/?page=2",
            "https://example.com/2024/06/",
            "https://example.com/2024/06/15/",
            "https://example.com/2024/",
            "https://example.com/tag/gardening/",
            "https://example.com/category/growing/",
            "https://example.com/author/tobias/",
            "https://example.com/archive/",
            "https://example.com/comment-page-2",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_feed_matches(self):
        for url in (
            "https://example.com/feed/",
            "https://example.com/feed/atom/",
            "https://example.com/comments/feed/",
            "https://example.com/rss/",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_duplicate_view_matches(self):
        for url in (
            "https://example.com/article/amp/",
            "https://example.com/article/?amp=1",
            "https://example.com/article/?print=1",
            "https://example.com/article/?preview=true",
            "https://example.com/article/print/",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_auth_matches(self):
        for url in (
            "https://example.com/login",
            "https://example.com/logout",
            "https://example.com/register",
            "https://example.com/signup",
            "https://example.com/my-account/orders/",
            "https://example.com/profile/settings",
            "https://example.com/password-reset",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_ecommerce_matches(self):
        for url in (
            "https://example.com/cart",
            "https://example.com/checkout/step1",
            "https://example.com/wishlist",
            "https://example.com/orders",
            "https://example.com/compare",
            "https://example.com/products.json",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_no_pattern_matches_an_address_for_a_campaign_referrer_or_share_parameter(self):
        """The crawler strips a tracking parameter and fetches the page; no pattern drops it."""
        for url in (
            "https://example.com/article?utm_source=newsletter",
            "https://example.com/?fbclid=abc123",
            "https://example.com/?gclid=xyz",
            "https://example.com/?msclkid=1",
            "https://example.com/?mc_cid=campaign1",
            "https://example.com/?mkt_tok=token",
            "https://example.com/?_hsenc=enc",
            "https://example.com/?igshid=ig",
            "https://example.com/?pk_campaign=spring",
            "https://example.com/?affiliate=partner",
            "https://example.com/docs?ref=sidebar",
            "https://example.com/post?replytocom=5",
            "https://example.com/post?share=twitter",
        ):
            assert not self._matches_any(url), f"should NOT exclude: {url}"

    def test_meta_and_static_matches(self):
        for url in (
            "https://example.com/sitemap.xml",
            "https://example.com/sitemap_index.xml",
            "https://example.com/robots.txt",
            "https://example.com/humans.txt",
            "https://example.com/favicon.ico",
            "https://example.com/.well-known/security.txt",
            "https://example.com/files/report.pdf",
            "https://example.com/img/logo.png",
            "https://example.com/video.mp4",
            "https://example.com/dist/app.js",
            "https://example.com/style.css",
        ):
            assert self._matches_any(url), f"should exclude: {url}"

    def test_content_urls_pass_through(self):
        """Real content URLs must NOT match any default pattern."""
        for url in (
            "https://example.com/",
            "https://example.com/blog/how-to-grow-basil",
            "https://example.com/docs/installation",
            "https://example.com/about-us/team",
            "https://example.com/products/widget-1000",
            "https://example.com/2024-annual-report",
            "https://example.com/tutorials/setup",
            "https://example.com/post/why-gardening-matters",
            "https://example.com/plant_problems/yellow-leaves",
        ):
            assert not self._matches_any(url), f"should NOT exclude: {url}"

    @pytest.mark.parametrize(("pattern", "url"), list(ADDRESS_FOR_EACH_DEFAULT_PATTERN.items()))
    def test_each_pattern_matches_the_address_it_exists_for(self, pattern, url):
        assert re.search(pattern, url), f"{pattern} should exclude: {url}"

    def test_the_address_table_has_one_row_for_each_default_pattern(self):
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        assert len(set(DEFAULT_CRAWL_EXCLUDE_PATTERNS)) == len(DEFAULT_CRAWL_EXCLUDE_PATTERNS)
        fixed = [
            p for p in DEFAULT_CRAWL_EXCLUDE_PATTERNS if not p.startswith(WIKI_NAMESPACE_START)
        ]
        assert set(ADDRESS_FOR_EACH_DEFAULT_PATTERN) == set(fixed)

    def test_the_default_list_has_one_pattern_for_each_wiki_namespace_in_order(self):
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        patterns = [p for p in DEFAULT_CRAWL_EXCLUDE_PATTERNS if p.startswith(WIKI_NAMESPACE_START)]
        assert len(patterns) == len(WIKI_NAMESPACE_ADDRESSES)
        for pattern, (kind, url) in zip(patterns, WIKI_NAMESPACE_ADDRESSES, strict=True):
            assert re.search(pattern, url), f"the {kind} pattern should exclude: {url}"

    @pytest.mark.parametrize("url", LOCALIZED_WIKI_ADDRESSES)
    def test_a_special_talk_category_or_user_page_in_another_language_is_excluded(self, url):
        assert self._matches_any(quote(url, safe=":/%")), f"should exclude: {url}"

    @pytest.mark.parametrize("url", ARTICLES_WITH_A_COLON)
    def test_an_article_with_a_colon_in_its_title_is_not_excluded(self, url):
        assert not self._matches_any(quote(url, safe=":/%")), f"should NOT exclude: {url}"

    @pytest.mark.parametrize("path", CONTENT_PATHS)
    def test_no_pattern_matches_a_content_address(self, path):
        from lilbee.core.config import DEFAULT_CRAWL_EXCLUDE_PATTERNS

        url = f"https://docs.example{path}"
        matching = [p for p in DEFAULT_CRAWL_EXCLUDE_PATTERNS if re.search(p, url)]
        assert matching == [], f"should NOT exclude: {url}"


class TestCrawlExcludePatternsValidator:
    def test_newline_separated_string_splits(self):
        """Env vars come in as strings; validator splits by newline."""
        from lilbee.core.config import Config

        result = Config._split_crawl_exclude_patterns("/page/\\d+\n/tag/\n/category/")
        assert result == ["/page/\\d+", "/tag/", "/category/"]

    def test_list_passes_through_unchanged(self):
        """TOML lists and programmatic lists pass through the validator."""
        from lilbee.core.config import Config

        result = Config._split_crawl_exclude_patterns(["/page/", "/tag/"])
        assert result == ["/page/", "/tag/"]

    def test_empty_string_yields_empty_list(self):
        """Empty env var collapses to an empty list, disabling the filter."""
        from lilbee.core.config import Config

        assert Config._split_crawl_exclude_patterns("") == []
        assert Config._split_crawl_exclude_patterns("\n\n  \n") == []


class TestConfigFileWrittenBeforeCrawlberg:
    def test_a_retry_count_above_the_crawler_limit_keeps_every_value_of_the_file(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            "crawl_retry_max_attempts = 25\ncrawl_max_depth = 2\ncrawl_timeout = 12\ntop_k = 7\n",
            encoding="utf-8",
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            loaded = Config()
        assert loaded.crawl_retry_max_attempts == 25
        assert loaded.crawl_max_depth == 2
        assert loaded.crawl_timeout == 12
        assert loaded.top_k == 7


class TestRemovedCrawlSettings:
    def test_saved_values_for_removed_crawl_settings_do_not_break_loading(self, tmp_path):
        """A config.toml written before the crawler settings were removed still loads."""
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            "crawl_browser_recycle_pages = 7\n"
            "crawl_convert_workers = 3\n"
            'chat_model = "ollama/keep:latest"\n',
            encoding="utf-8",
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
            assert c.chat_model == "ollama/keep:latest"
            assert not hasattr(c, "crawl_browser_recycle_pages")
            assert not hasattr(c, "crawl_convert_workers")


# Flag lists crawlberg 1.9.0 refuses at engine creation; lilbee stores each one as given.
REFUSED_BY_CRAWLBERG: tuple[list[str], ...] = (
    ["--headless=new"],
    ["--user-data-dir=/x"],
    ["disable-gpu"],
    ["--Lang=fr"],
    ["--disable-gpu", "--disable-gpu"],
)


class TestCrawlBrowserExtraArgs:
    def test_default_trims_shared_memory_and_gpu_use(self):
        assert Config().crawl_browser_extra_args == ["--disable-dev-shm-usage", "--disable-gpu"]

    def test_newline_string_from_config_toml_loads_as_a_list(self, tmp_path):
        (tmp_path / "config.toml").write_text(
            'crawl_browser_extra_args = "--lang=fr\\n--mute-audio"\n', encoding="utf-8"
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_browser_extra_args == ["--lang=fr", "--mute-audio"]

    def test_env_var_splits_on_newlines_and_drops_blank_lines(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CRAWL_BROWSER_EXTRA_ARGS"] = "--lang=fr\n\n  --mute-audio  \n"
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_browser_extra_args == ["--lang=fr", "--mute-audio"]

    def test_toml_list_passes_through(self, tmp_path):
        (tmp_path / "config.toml").write_text(
            'crawl_browser_extra_args = ["--user-agent=Lilbee Test/1.0"]\n', encoding="utf-8"
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_browser_extra_args == ["--user-agent=Lilbee Test/1.0"]

    def test_empty_list_is_valid(self):
        assert Config(crawl_browser_extra_args=[]).crawl_browser_extra_args == []

    @pytest.mark.parametrize("flags", REFUSED_BY_CRAWLBERG, ids=repr)
    def test_a_flag_crawlberg_refuses_is_stored_unchecked(self, flags: list[str]):
        assert Config(crawl_browser_extra_args=flags).crawl_browser_extra_args == flags

    def test_a_flag_crawlberg_refuses_loads_from_the_env_var_beside_other_settings(self, tmp_path):
        (tmp_path / "config.toml").write_text(
            'chat_model = "ollama/keep:latest"\n', encoding="utf-8"
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        env["LILBEE_CRAWL_BROWSER_EXTRA_ARGS"] = "--headless=new\ndisable-gpu"
        with mock.patch.dict(os.environ, env, clear=True):
            loaded = Config()
            assert loaded.crawl_browser_extra_args == ["--headless=new", "disable-gpu"]
            assert loaded.chat_model == "ollama/keep:latest"

    def test_a_flag_crawlberg_refuses_loads_from_config_toml_beside_other_settings(self, tmp_path):
        (tmp_path / "config.toml").write_text(
            'crawl_browser_extra_args = "--Lang=fr\\n--user-data-dir=/x"\n'
            'chat_model = "ollama/keep:latest"\n',
            encoding="utf-8",
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            loaded = Config()
            assert loaded.crawl_browser_extra_args == ["--Lang=fr", "--user-data-dir=/x"]
            assert loaded.chat_model == "ollama/keep:latest"


class TestCrawlRespectRobotsTxt:
    def test_default_honours_robots_txt(self):
        assert Config().crawl_respect_robots_txt is True

    def test_env_var_turns_it_off(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CRAWL_RESPECT_ROBOTS_TXT"] = "false"
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_respect_robots_txt is False

    def test_config_toml_turns_it_off(self, tmp_path):
        (tmp_path / "config.toml").write_text(
            "crawl_respect_robots_txt = false\n", encoding="utf-8"
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_respect_robots_txt is False


class TestCrawlUserAgent:
    def test_default_is_no_override(self):
        assert Config().crawl_user_agent == ""

    def test_env_var_sets_the_override(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CRAWL_USER_AGENT"] = "Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0.0.0"
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_user_agent == "Mozilla/5.0 (X11; Linux x86_64) Chrome/120.0.0.0"

    def test_config_toml_sets_the_override(self, tmp_path):
        (tmp_path / "config.toml").write_text('crawl_user_agent = "Probe/1.0"\n', encoding="utf-8")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_user_agent == "Probe/1.0"

    @pytest.mark.parametrize(
        ("value", "stored"), [("  Probe/1.0  ", "Probe/1.0"), ("   ", "")], ids=["padded", "blank"]
    )
    def test_surrounding_whitespace_is_dropped(self, value: str, stored: str):
        assert Config(crawl_user_agent=value).crawl_user_agent == stored

    @pytest.mark.parametrize("value", ["Probe\n1.0", "Probe\r1.0", "Probe\x001.0", "Probe\x7f"])
    def test_a_control_character_is_refused_with_the_setting_named(self, value: str):
        with pytest.raises(ValidationError, match="crawl_user_agent holds a control character"):
            Config(crawl_user_agent=value)


class TestCrawlLoginHost:
    _NOT_A_HOST = "crawl_login_host must be a host name, such as wiki.example.com"

    @pytest.mark.parametrize(
        "value", ["https://wiki.example.com/", "wiki.example.com/wiki", "a@wiki.example.com"]
    )
    def test_config_toml_with_a_url_takes_the_default_and_warns(self, tmp_path, value):
        built, warnings = _build_with(tmp_path, f'crawl_login_host = "{value}"\n')
        assert built.crawl_login_host == ""
        assert len(warnings) == 1
        assert self._NOT_A_HOST in warnings[0]
        assert warnings[0].endswith("crawl_login_host uses its default")

    def test_a_url_in_the_environment_stops_the_load_with_one_line(self, tmp_path):
        line = _refusal_of(tmp_path, "", LILBEE_CRAWL_LOGIN_HOST="https://wiki.example.com")
        assert line == (
            f"LILBEE_CRAWL_LOGIN_HOST = 'https://wiki.example.com' is refused ({self._NOT_A_HOST})"
        )

    @pytest.mark.parametrize("value", ["wiki.example.com", "Wiki.example.com:8443", ""])
    def test_a_bare_host_loads_from_both_sources(self, tmp_path, value):
        from_toml, warnings = _build_with(tmp_path, f'crawl_login_host = "{value}"\n')
        assert (from_toml.crawl_login_host, warnings) == (value, ())
        from_env, _ = _build_with(tmp_path, "", LILBEE_CRAWL_LOGIN_HOST=value)
        assert from_env.crawl_login_host == value


class TestCrawlBrowserExtraWait:
    def test_default_is_no_extra_wait(self):
        assert Config().crawl_browser_extra_wait_ms == 0

    def test_env_var_sets_the_wait(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CRAWL_BROWSER_EXTRA_WAIT_MS"] = "2500"
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_browser_extra_wait_ms == 2500

    def test_config_toml_turns_the_wait_off(self, tmp_path):
        (tmp_path / "config.toml").write_text("crawl_browser_extra_wait_ms = 0\n", encoding="utf-8")
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            assert Config().crawl_browser_extra_wait_ms == 0

    def test_a_negative_wait_is_refused_with_the_setting_named(self):
        with pytest.raises(ValidationError, match="crawl_browser_extra_wait_ms"):
            Config(crawl_browser_extra_wait_ms=-1)

    def test_a_wait_that_overflows_the_engine_is_refused_with_the_setting_named(self):
        with pytest.raises(ValidationError, match="crawl_browser_extra_wait_ms"):
            Config(crawl_browser_extra_wait_ms=2**64)

    def test_ten_minutes_is_the_longest_wait_accepted(self):
        assert Config(crawl_browser_extra_wait_ms=600_000).crawl_browser_extra_wait_ms == 600_000
        with pytest.raises(ValidationError, match="crawl_browser_extra_wait_ms"):
            Config(crawl_browser_extra_wait_ms=600_001)

    def test_an_hour_is_the_longest_crawl_timeout_accepted(self):
        assert Config(crawl_timeout=3600).crawl_timeout == 3600
        with pytest.raises(ValidationError, match="crawl_timeout"):
            Config(crawl_timeout=3601)


# Each crawl setting that reaches the engine as a number, with the largest value it accepts.
CRAWL_NUMBER_BOUNDS = {
    "crawl_mean_delay": 3600.0,
    "crawl_max_delay_range": 3600.0,
    "crawl_retry_base_delay_min": 3600.0,
    "crawl_retry_base_delay_max": 3600.0,
    "crawl_retry_max_backoff": 3600.0,
    "crawl_max_depth": 100,
    "crawl_max_pages": 10_000_000,
    "crawl_safety_max_pages": 10_000_000,
    "crawl_concurrent_requests": 256,
}


# The per-crawl depth and page limits with the lowest value each accepts.
CRAWL_NUMBER_LOWEST = {"crawl_max_depth": 0, "crawl_max_pages": 1}


class TestCrawlNumberBounds:
    @pytest.mark.parametrize("name", CRAWL_NUMBER_BOUNDS)
    def test_the_largest_value_is_accepted(self, name):
        limit = CRAWL_NUMBER_BOUNDS[name]
        assert getattr(Config(**{name: limit}), name) == limit

    @pytest.mark.parametrize("name", CRAWL_NUMBER_BOUNDS)
    def test_one_more_than_the_largest_value_is_refused_with_the_setting_named(self, name):
        with pytest.raises(ValidationError, match=name):
            Config(**{name: CRAWL_NUMBER_BOUNDS[name] + 1})

    @pytest.mark.parametrize(("name", "lowest"), CRAWL_NUMBER_LOWEST.items())
    def test_the_lowest_value_is_accepted(self, name, lowest):
        assert getattr(Config(**{name: lowest}), name) == lowest

    @pytest.mark.parametrize("name", CRAWL_NUMBER_LOWEST)
    @pytest.mark.parametrize("below", [-1, -5])
    def test_a_negative_value_is_refused_with_the_setting_named(self, name, below):
        with pytest.raises(ValidationError, match=name):
            Config(**{name: below})

    @pytest.mark.parametrize("name", CRAWL_NUMBER_BOUNDS)
    def test_a_value_that_overflows_the_engine_is_refused_with_the_setting_named(self, name):
        with pytest.raises(ValidationError, match=name):
            Config(**{name: 2**64})

    @pytest.mark.parametrize(
        "name", [n for n, v in CRAWL_NUMBER_BOUNDS.items() if isinstance(v, float)]
    )
    @pytest.mark.parametrize("value", [1e300, float("inf")])
    def test_a_huge_or_infinite_delay_is_refused_with_the_setting_named(self, name, value):
        with pytest.raises(ValidationError, match=name):
            Config(**{name: value})


class TestPlainEnvSourceSkipsEmpty:
    def test_empty_chat_model_uses_default(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CHAT_MODEL"] = ""
        with mock.patch.dict(os.environ, env, clear=True):
            c = Config()
        assert c.chat_model == ""  # default, not empty


_TOML_VISION = "org/Test-Vision-GGUF/test-vision-Q4_K_M.gguf"
_TOML_RERANKER = "org/Test-Rerank-GGUF/test-rerank-Q4_K_M.gguf"
_TOML_CHAT = "ollama/toml-chat:latest"


class TestEmptyValueClearsModelRole:
    """An empty env or config.toml value clears a model role that can be off, and nothing else."""

    @staticmethod
    def _config(tmp_path: Path, **env_values: str) -> Config:
        (tmp_path / "config.toml").write_text(
            f'vision_model = "{_TOML_VISION}"\n'
            f'reranker_model = "{_TOML_RERANKER}"\n'
            f'chat_model = "{_TOML_CHAT}"\n'
            "chunk_size = 777\n",
            encoding="utf-8",
        )
        env = clean_env(tmp_path)
        env.update(env_values)
        with mock.patch.dict(os.environ, env, clear=True):
            return Config()

    def test_unset_env_keeps_the_config_toml_vision_model(self, tmp_path):
        assert self._config(tmp_path).vision_model == _TOML_VISION

    def test_empty_env_clears_the_vision_model_and_keeps_other_toml_fields(self, tmp_path):
        c = self._config(tmp_path, LILBEE_VISION_MODEL="")
        assert c.vision_model == ""
        assert c.reranker_model == _TOML_RERANKER
        assert c.chunk_size == 777

    def test_whitespace_env_clears_the_vision_model(self, tmp_path):
        assert self._config(tmp_path, LILBEE_VISION_MODEL="   ").vision_model == ""

    def test_a_valid_env_ref_wins_over_config_toml(self, tmp_path):
        ref = "org/Other-Vision-GGUF/other-Q4_K_M.gguf"
        assert self._config(tmp_path, LILBEE_VISION_MODEL=ref).vision_model == ref

    def test_empty_env_clears_the_reranker_model(self, tmp_path):
        c = self._config(tmp_path, LILBEE_RERANKER_MODEL="")
        assert c.reranker_model == ""
        assert c.vision_model == _TOML_VISION

    def test_empty_env_on_a_required_role_or_number_still_counts_as_unset(self, tmp_path):
        c = self._config(tmp_path, LILBEE_CHAT_MODEL="", LILBEE_CHUNK_SIZE="")
        assert c.chat_model == _TOML_CHAT
        assert c.chunk_size == 777

    @pytest.mark.parametrize(
        ("field", "raw", "expected"),
        [
            ("vision_model", None, False),
            ("vision_model", "", True),
            ("reranker_model", "", True),
            ("chat_model", "", False),
            ("chunk_size", "", False),
            ("chunk_size", "5", True),
            ("chunk_size", 0, True),
            ("ocr", "off", True),
        ],
    )
    def test_value_is_set(self, field, raw, expected):
        assert value_is_set(field, raw) is expected

    def test_config_toml_keeps_an_empty_clearable_role_and_drops_other_empties(self, tmp_path):
        toml_path = tmp_path / "config.toml"
        toml_path.write_text(
            'vision_model = ""\nreranker_model = ""\nchat_model = ""\nchunk_size = ""\ntop_k = 9\n',
            encoding="utf-8",
        )
        expected = {"vision_model": "", "reranker_model": "", "top_k": 9}
        assert read_layers(tmp_path).user == expected
        assert _TomlSource(Config, toml_path)() == expected


@pytest.fixture()
def _task_validation_enabled():
    """Unset the conftest-level bypass so validate_model_task_assignment fires."""
    prev = os.environ.pop("LILBEE_SKIP_MODEL_TASK_VALIDATION", None)
    try:
        yield
    finally:
        if prev is not None:
            os.environ["LILBEE_SKIP_MODEL_TASK_VALIDATION"] = prev


class TestValidateModelTaskAssignment:
    """The single write-boundary check for role-slot assignment."""

    def test_chat_slot_accepts_chat_model(self, _task_validation_enabled):
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        ref = f"{PICKS_CHAT[0].hf_repo}/tiny-1b-Q4_K_M.gguf"
        assert (
            validate_model_task_assignment(
                "chat_model", ref, hf_client_for=lambda: get_services().hf_client
            )
            == ref
        )

    def test_chat_slot_rejects_vision_model(self, _task_validation_enabled):
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="vision"):
            validate_model_task_assignment(
                "chat_model",
                PICKS_VISION[0].hf_repo,
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_chat_slot_rejects_reranker_model(self, _task_validation_enabled):
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="rerank"):
            validate_model_task_assignment(
                "chat_model",
                PICKS_RERANK[0].hf_repo,
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_embedding_slot_rejects_chat_model(self, _task_validation_enabled):
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="chat"):
            validate_model_task_assignment(
                "embedding_model",
                PICKS_CHAT[0].hf_repo,
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_vision_slot_rejects_chat_model(self, _task_validation_enabled):
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="chat"):
            validate_model_task_assignment(
                "vision_model",
                PICKS_CHAT[0].hf_repo,
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_reranker_slot_rejects_vision_model(self, _task_validation_enabled):
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="vision"):
            validate_model_task_assignment(
                "reranker_model",
                PICKS_VISION[0].hf_repo,
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_empty_string_passes_through(self, _task_validation_enabled):
        """Empty or whitespace refs bypass validation (role unset)."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        assert (
            validate_model_task_assignment(
                "vision_model", "", hf_client_for=lambda: get_services().hf_client
            )
            == ""
        )
        assert (
            validate_model_task_assignment(
                "reranker_model", "   ", hf_client_for=lambda: get_services().hf_client
            )
            == "   "
        )

    def test_provider_prefix_bypasses_catalog(self, _task_validation_enabled):
        """Provider-prefixed refs (ollama/, openai/, ...) bypass the featured
        catalog check entirely; routing handles task taxonomy at the wire.
        """
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        ref = "ollama/qwen3:0.6b"
        assert (
            validate_model_task_assignment(
                "chat_model", ref, hf_client_for=lambda: get_services().hf_client
            )
            == ref
        )

    def test_bare_hf_repo_canonicalizes_to_the_picks_ref(self, _task_validation_enabled):
        """A bare ``hf_repo`` that is a current pick resolves to that pick's ref."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        repo = PICKS_RERANK[0].hf_repo
        assert (
            validate_model_task_assignment(
                "reranker_model", repo, hf_client_for=lambda: get_services().hf_client
            )
            == repo
        )

    def test_out_of_catalog_rejected(self, _task_validation_enabled):
        """Refs that are neither featured nor installed are rejected as not installed."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="not installed"):
            validate_model_task_assignment(
                "chat_model",
                "totally-unknown-model:99b",
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_skip_env_var_disables_check(self, tmp_path):
        """LILBEE_SKIP_MODEL_TASK_VALIDATION bypasses the role check when pytest is imported."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with mock.patch.dict(os.environ, {"LILBEE_SKIP_MODEL_TASK_VALIDATION": "1"}):
            # Bypass: returns input unchanged, does not raise.
            result = validate_model_task_assignment(
                "chat_model",
                "totally-unknown-model:99b",
                hf_client_for=lambda: get_services().hf_client,
            )
        assert result == "totally-unknown-model:99b"

    def test_skip_env_var_alone_does_not_bypass_in_production(self, tmp_path):
        """Shell-level env var without the pytest sentinel must not bypass validation."""
        import sys

        from lilbee.modelhub.role_validator import validate_model_task_assignment

        saved_pytest = sys.modules.pop("pytest", None)
        try:
            with (
                mock.patch.dict(os.environ, {"LILBEE_SKIP_MODEL_TASK_VALIDATION": "1"}),
                pytest.raises(ValueError, match="not installed"),
            ):
                validate_model_task_assignment(
                    "chat_model",
                    "totally-unknown-model:99b",
                    hf_client_for=lambda: get_services().hf_client,
                )
        finally:
            if saved_pytest is not None:
                sys.modules["pytest"] = saved_pytest

    def test_task_mismatch_carries_structured_fields(self, _task_validation_enabled):
        """TaskMismatchError carries the structured fields each surface needs to format messages."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError, validate_model_task_assignment

        vision = PICKS_VISION[0].hf_repo
        with pytest.raises(TaskMismatchError) as exc_info:
            validate_model_task_assignment(
                "chat_model", vision, hf_client_for=lambda: get_services().hf_client
            )

        err = exc_info.value
        assert err.ref == vision
        assert err.entry_task == ModelTask.VISION
        assert err.expected_task == ModelTask.CHAT

    def test_installed_non_featured_chat_model_accepted(self, _task_validation_enabled):
        """A non-featured chat model installed locally is a valid chat_model assignment."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment
        from tests.conftest import install_fake_model

        ref = install_fake_model(
            "MaziyarPanahi/Qwen3-1.7B-GGUF", "Qwen3-1.7B.Q4_K_M.gguf", task="chat"
        )
        assert (
            validate_model_task_assignment(
                "chat_model", ref, hf_client_for=lambda: get_services().hf_client
            )
            == ref
        )

    def test_bare_non_featured_repo_canonicalizes_to_installed_quant(
        self, _task_validation_enabled
    ):
        """A bare non-featured repo persists as the installed quant's full ref."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment
        from tests.conftest import install_fake_model

        ref = install_fake_model(
            "bartowski/SmolLM2-360M-Instruct-GGUF",  # pragma: allowlist secret
            "SmolLM2-360M-Q4_K_M.gguf",
            task="chat",
        )
        result = validate_model_task_assignment(
            "chat_model",
            "bartowski/SmolLM2-360M-Instruct-GGUF",
            hf_client_for=lambda: get_services().hf_client,  # pragma: allowlist secret
        )
        assert result == ref

    def test_bare_non_featured_repo_without_install_rejected(self, _task_validation_enabled):
        """A bare non-featured repo with no installed quant is rejected as not installed."""
        from lilbee.modelhub.role_validator import validate_model_task_assignment

        with pytest.raises(ValueError, match="not installed"):
            validate_model_task_assignment(
                "chat_model",
                "org/Never-Pulled-GGUF",
                hf_client_for=lambda: get_services().hf_client,
            )

    def test_installed_non_featured_wrong_role_rejected(self, _task_validation_enabled):
        """An installed non-featured chat model in the reranker slot raises TaskMismatchError."""
        from lilbee.catalog.types import ModelTask
        from lilbee.modelhub.role_validator import TaskMismatchError, validate_model_task_assignment
        from tests.conftest import install_fake_model

        ref = install_fake_model(
            "MaziyarPanahi/Qwen3-1.7B-GGUF", "Qwen3-1.7B.Q4_K_M.gguf", task="chat"
        )
        with pytest.raises(TaskMismatchError) as exc_info:
            validate_model_task_assignment(
                "reranker_model", ref, hf_client_for=lambda: get_services().hf_client
            )
        assert exc_info.value.entry_task == ModelTask.CHAT
        assert exc_info.value.expected_task == ModelTask.RERANK


class TestBuildCfg:
    """The cfg builder returns the config and the warnings its sources reported."""

    def test_a_clean_load_reports_no_warning(self, tmp_path):
        from lilbee.core.config.model import _build_cfg

        env = clean_env(tmp_path)
        env["LILBEE_SKIP_TOML_CONFIG"] = "1"
        with mock.patch.dict(os.environ, env, clear=True):
            _, warnings = _build_cfg()
        assert warnings == ()

    def test_fresh_import_honors_toml_model_fields(self, tmp_path):
        """A config.toml with model refs must survive first package import.

        The model-ref validator imports the catalog package, which once imported
        cfg back at module level: on a fresh interpreter the cycle rejected every
        config.toml carrying a model field, silently falling back to defaults.
        Only a subprocess exercises the fresh-import path, so this test shells out.
        """
        pinned = "unsloth/MiniMax-M2-GGUF/Q4_K_M/MiniMax-M2-Q4_K_M-00001-of-00003.gguf"
        (tmp_path / "config.toml").write_text(
            f'chat_model = "{pinned}"\nchat_n_ctx_target = 131072\n'
        )
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        env["PATH"] = os.environ["PATH"]
        probe = (
            "import json\n"
            "from lilbee.core.config import cfg, load_warnings\n"
            "print(json.dumps({'warnings': list(load_warnings), "
            "'chat_model': str(cfg.chat_model)}))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True
        )
        payload = json.loads(result.stdout)
        assert payload["warnings"] == []
        assert payload["chat_model"] == pinned

    def test_empty_string_persisted_nullable_uses_default(self, tmp_path):
        """Legacy bug: set_setting wrote None as ""; pydantic can't coerce.

        Empty-string TOML values must be treated as missing so a stale
        config from before that fix doesn't crash the whole Config load.
        """
        from lilbee.core.config.model import _build_cfg

        toml_path = tmp_path / "config.toml"
        toml_path.write_text('max_tokens = ""\n')
        env = clean_env()
        env["LILBEE_DATA"] = str(tmp_path)
        with mock.patch.dict(os.environ, env, clear=True):
            built_cfg, warnings = _build_cfg()
        assert warnings == ()
        assert built_cfg.max_tokens is None


def _build_with(tmp_path, toml: str, **env: str):
    """Build cfg from *toml* in a fresh data root and *env*; return it with its load warnings."""
    from lilbee.core.config.model import _build_cfg

    (tmp_path / "config.toml").write_text(toml, encoding="utf-8")
    with mock.patch.dict(os.environ, {**clean_env(tmp_path), **env}, clear=True):
        return _build_cfg()


class TestSkipTomlConfig:
    def test_the_load_reads_no_config_toml_while_the_variable_is_one(self, tmp_path):
        """The twin: the same file sets top_k and warns once the variable is gone or is not 1."""
        toml = 'top_k = 9\nchunk_size = "big"\n'
        skipped, quiet = _build_with(tmp_path, toml, LILBEE_SKIP_TOML_CONFIG="1")
        assert Config.model_fields["top_k"].default != 9
        assert (skipped.top_k, quiet) == (Config.model_fields["top_k"].default, ())
        for env in ({}, {"LILBEE_SKIP_TOML_CONFIG": "0"}):
            read, warnings = _build_with(tmp_path, toml, **env)
            assert read.top_k == 9
            assert warnings == (
                "config.toml: chunk_size = 'big' is not a whole number; "
                "chunk_size uses its default",
            )


# A TOML value no scalar, path, list or table setting takes as it stands.
_HOSTILE_TOML_VALUES = ("[[1]]", "{ a = [1] }", "-1", "1.5", "true", '"many"', '"\\u0000"')


class TestABadValueInConfigTomlKeepsTheRest:
    """One value config.toml cannot use drops that key alone, with a warning."""

    @pytest.mark.parametrize(
        ("key", "bad", "default"),
        [
            ("ocr", '"OFF"', OcrMode.AUTO),
            ("ocr", "true", OcrMode.AUTO),
            ("kv_cache_type", '"q9"', KvCacheType.Q8_0),
            ("fts_language", '"Klingon"', FtsLanguage.ENGLISH),
            ("chat_mode", '"banter"', ChatMode.SEARCH),
        ],
    )
    def test_the_bad_key_takes_its_default_and_every_other_key_loads(
        self, tmp_path, key, bad, default
    ):
        toml = (
            f"{key} = {bad}\ntop_k = 7\n"
            f'vision_model = "{_SAMPLE_VISION_REF}"\n'
            'gemini_api_key = "sk-kept"\n'  # pragma: allowlist secret
        )
        built, warnings = _build_with(tmp_path, toml)
        assert getattr(built, key) == default
        assert built.top_k == 7
        assert built.vision_model == _SAMPLE_VISION_REF
        assert built.gemini_api_key == "sk-kept"  # pragma: allowlist secret
        assert [w for w in warnings if w.startswith(f"config.toml: {key} = ")] == list(warnings)
        assert len(warnings) == 1

    @pytest.mark.parametrize(
        ("line", "warning"),
        [
            (
                'ocr = "OFF"',
                "config.toml: ocr = 'OFF' is not one of auto, all, off; ocr uses its default",
            ),
            (
                'top_k = "many"',
                "config.toml: top_k = 'many' is not a whole number; top_k uses its default",
            ),
            ("top_k = 0", "config.toml: top_k = 0 is not 1 or more; top_k uses its default"),
            (
                'max_distance = "far"',
                "config.toml: max_distance = 'far' is not a number; max_distance uses its default",
            ),
            (
                'auto_sync = "maybe"',
                "config.toml: auto_sync = 'maybe' is not true or false; auto_sync uses its default",
            ),
            (
                'num_ctx = "many"',
                "config.toml: num_ctx = 'many' is not a whole number; num_ctx uses its default",
            ),
            (
                'force_ocr_pages = "abc"',
                "config.toml: force_ocr_pages = 'abc' is refused "
                "(force_ocr_pages: 'abc' is not a page number); force_ocr_pages uses its default",
            ),
            (
                'linked_roots = "notatable"',
                "config.toml: linked_roots = 'notatable' is not a table of names and values; "
                "linked_roots uses its default",
            ),
            ("theme = 5", "config.toml: theme = 5 is not text; theme uses its default"),
            (
                "documents_dir = 5",
                "config.toml: documents_dir = 5 is not a path; documents_dir uses its default",
            ),
            (
                "data_root = 5",
                "config.toml: data_root = 5 is not a value data_root accepts; "
                "data_root uses its default",
            ),
        ],
    )
    def test_the_warning_names_the_key_the_value_and_what_is_allowed(self, tmp_path, line, warning):
        built, warnings = _build_with(tmp_path, f"{line}\nchunk_size = 321\n")
        assert warnings == (warning,)
        assert built.chunk_size == 321

    @pytest.mark.parametrize(
        "key", [name for name in Config.model_fields if name != "chunk_overlap"]
    )
    def test_a_bad_value_of_any_type_on_any_setting_keeps_its_sibling(self, tmp_path, key):
        """Each setting, each hostile value: the load holds, and a warned key has its default."""
        defaults, _ = _build_with(tmp_path, "")
        refused = False
        for bad in _HOSTILE_TOML_VALUES:
            built, warnings = _build_with(tmp_path, f"{key} = {bad}\nchunk_overlap = 33\n")
            assert built.chunk_overlap == 33, (key, bad)
            if warnings:
                assert all(w.startswith(f"config.toml: {key} = ") for w in warnings), warnings
                assert getattr(built, key) == getattr(defaults, key), (key, bad)
                refused = True
        if Config.model_fields[key].annotation in (int, float):
            assert refused, key

    def test_the_hostile_values_cover_many_settings(self):
        fields = [name for name in Config.model_fields if name != "chunk_overlap"]
        plain = [name for name in fields if Config.model_fields[name].annotation in (int, float)]
        assert len(fields) > 150
        assert len(plain) > 50

    @pytest.mark.parametrize(
        ("key", "stored", "loaded"),
        [("fts_language", "german", FtsLanguage.GERMAN), ("chat_mode", "CHAT", ChatMode.CHAT)],
    )
    def test_a_value_the_field_normalizes_is_kept(self, tmp_path, key, stored, loaded):
        built, warnings = _build_with(tmp_path, f'{key} = "{stored}"\n')
        assert warnings == ()
        assert getattr(built, key) is loaded

    def test_a_valid_env_value_still_wins_over_the_bad_toml_value(self, tmp_path):
        built, warnings = _build_with(tmp_path, 'ocr = "OFF"\ntop_k = 7\n', LILBEE_OCR="all")
        assert built.ocr is OcrMode.ALL
        assert built.top_k == 7
        assert warnings == (
            "config.toml: ocr = 'OFF' is not one of auto, all, off; LILBEE_OCR sets ocr",
        )

    def test_a_retired_enable_ocr_line_is_ignored_without_a_warning(self, tmp_path):
        default, _ = _build_with(tmp_path, "")
        for stored in ("enable_ocr = false", "enable_ocr = true", 'enable_ocr = "off"'):
            built, warnings = _build_with(tmp_path, f"{stored}\ntop_k = 7\n")
            assert built.ocr is default.ocr
            assert built.ocr is OcrMode.AUTO
            assert built.top_k == 7
            assert warnings == ()

    def test_a_retired_enable_ocr_line_does_not_outrank_ocr(self, tmp_path):
        built, warnings = _build_with(tmp_path, 'enable_ocr = true\nocr = "all"\n')
        assert built.ocr is OcrMode.ALL
        assert warnings == ()

    @pytest.mark.parametrize("variable", ["LILBEE_ENABLE_OCR", "LILBEE_OCR_FORCE"])
    @pytest.mark.parametrize("value", ["0", "1", "bogus"])
    def test_a_retired_ocr_variable_neither_stops_the_load_nor_sets_ocr(
        self, tmp_path, variable, value
    ):
        built, warnings = _build_with(tmp_path, "top_k = 7\n", **{variable: value})
        with mock.patch.dict(os.environ, {**clean_env(tmp_path), variable: value}, clear=True):
            refuse_environment()
        assert built.ocr is OcrMode.AUTO
        assert built.top_k == 7
        assert warnings == ()

    def test_a_bad_value_in_both_sources_stops_on_the_variable(self, tmp_path):
        (tmp_path / "config.toml").write_text('ocr = "nope"\ntop_k = 7\n', encoding="utf-8")
        line = "LILBEE_OCR = 'bogus' is not one of auto, all, off"
        with (
            mock.patch.dict(os.environ, {**clean_env(tmp_path), "LILBEE_OCR": "bogus"}, clear=True),
            pytest.raises(RefusedVariableError, match=f"^{re.escape(line)}$"),
        ):
            Config()

    def test_a_stale_model_ref_drops_that_key_alone(self, tmp_path):
        built, warnings = _build_with(tmp_path, 'chat_model = "qwen3:0.6b"\ntop_k = 7\n')
        assert (built.chat_model, built.top_k) == ("", 7)
        assert len(warnings) == 1
        assert "must be a HuggingFace ref" in "".join(warnings)

    def test_a_file_that_is_not_toml_is_ignored_with_a_warning(self, tmp_path):
        built, warnings = _build_with(tmp_path, "top_k = = 7\n")
        assert built.top_k == Config.model_fields["top_k"].default
        assert warnings == (f"Failed to read {built.data_root / 'config.toml'}, ignoring",)

    @pytest.mark.parametrize("blank", ['""', '"  "', '"\\t"'])
    def test_a_blank_string_is_unset(self, tmp_path, blank):
        built, warnings = _build_with(tmp_path, f"ocr = {blank}\ntop_k = 7\n")
        assert (built.ocr, built.top_k) == (OcrMode.AUTO, 7)
        assert warnings == ()


# A string no number, flag, choice, page list, table or model setting takes from a variable.
_HOSTILE_ENV_VALUES = ("many", "-1", "1.5", "{", "qwen3:0.6b")

# Valid values of several types that config.toml holds; none is the setting's default.
_STORED_TOML = (
    'top_k = 7\nocr = "off"\nsessions_enabled = false\nmax_distance = 0.25\n'
    'num_ctx = 2048\nforce_ocr_pages = [2, 4]\nreranker_type = "llm"\n'
    f'vision_model = "{_SAMPLE_VISION_REF}"\n'
    '[linked_roots]\nnotes = "/kept/notes"\n'
)

# One refused variable per kind of setting: the value, a valid stored value, and the reason.
_REFUSED_VARIABLES = [
    ("top_k", "many", "7", "is not a whole number"),
    ("top_k", "0", "7", "is not 1 or more"),
    ("ocr", "OFF", '"off"', "is not one of auto, all, off"),
    ("llm_provider", "local", '"remote"', "is not one of auto, remote"),
    ("auto_sync", "maybe", "false", "is not true or false"),
    ("sessions_enabled", "flase", "false", "is not true or false"),
    ("max_distance", "far", "0.25", "is not a number"),
    ("num_ctx", "many", "2048", "is not a whole number"),
    (
        "force_ocr_pages",
        "abc",
        "[2, 4]",
        "is refused (force_ocr_pages: 'abc' is not a page number)",
    ),
]

# The settings whose refused variable falls back: a value origin/main took as auto or off,
# a valid stored value that is not the default, and the default the load ends on.
_FALLBACK_VARIABLES = [
    ("flash_attention", "enabled", "true", None),
    ("n_gpu_layers", "all", "12", None),
    ("gpu_devices", "cpu", '"0,1"', None),
    ("semantic_chunking", "auto", "true", False),
]


# The text, path and collection settings whose own rule refuses a hostile string.
_OPEN_SETTINGS_THAT_REFUSE = {
    "chat_model",
    "embedding_model",
    "vision_model",
    "reranker_model",
    "force_ocr_pages",
    "ocr_language",
    "placement",
    "crawl_login_host",
}

# No variable sets these: the load warns that the variable is ignored and never stops.
_SETTINGS_NO_VARIABLE_SETS = {"linked_roots"} | SERVICE_ONLY_FIELDS


_TEXT = "text"


def _kind_of(field) -> str:
    """flag, choice or number, "optional" before it when None is allowed, else text."""
    annotation = field.annotation
    optional = get_origin(annotation) in (Union, types.UnionType)
    members = [m for m in get_args(annotation) if m is not type(None)] if optional else [annotation]
    for kind, base in (("flag", bool), ("choice", Enum), ("number", (int, float))):
        if all(isinstance(member, type) and issubclass(member, base) for member in members):
            return f"optional {kind}" if optional else kind
    return _TEXT


def _refusal_of(tmp_path, toml: str, **env: str) -> str | None:
    """The line Config() stops with for *toml* and *env*, or None when it builds."""
    (tmp_path / "config.toml").write_text(toml, encoding="utf-8")
    with mock.patch.dict(os.environ, {**clean_env(tmp_path), **env}, clear=True):
        try:
            Config()
        except RefusedVariableError as refused:
            return str(refused)
    return None


class TestARefusedVariableStops:
    """A LILBEE_* value its setting refuses stops the load with one line, whatever is stored."""

    @staticmethod
    def _run(tmp_path, variable: str, *args: str) -> subprocess.CompletedProcess[str]:
        """Run a fresh interpreter with *variable* set to a value its setting refuses."""
        env = {
            **clean_env(tmp_path),
            variable: "bogus",
            "LILBEE_NO_SPLASH": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        return subprocess.run(
            [sys.executable, *args],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=120,
        )

    @pytest.mark.parametrize(
        ("variable", "key", "stored", "expected"),
        [
            ("LILBEE_OCR", "ocr", '"off"', "one of auto, all, off"),
            ("LILBEE_LLM_PROVIDER", "llm_provider", '"remote"', "one of auto, remote"),
            ("LILBEE_TOP_K", "top_k", "7", "a whole number"),
            ("LILBEE_SESSIONS_ENABLED", "sessions_enabled", "true", "true or false"),
        ],
    )
    def test_a_real_command_exits_1_with_one_line_and_help_still_prints(
        self, tmp_path, variable, key, stored, expected
    ):
        """config.toml holds a valid value for the same key, and the command still stops."""
        (tmp_path / "config.toml").write_text(f"{key} = {stored}\n", encoding="utf-8")
        line = f"{variable} = 'bogus' is not {expected}"

        ran = self._run(tmp_path, variable, "-m", "lilbee", "status")
        assert ran.returncode == 1
        assert ran.stderr.splitlines() == [f"Error: {line}"]
        assert ran.stdout == ""

        as_json = self._run(tmp_path, variable, "-m", "lilbee", "--json", "status")
        assert as_json.returncode == 1
        assert json.loads(as_json.stdout) == {"error": line}
        assert as_json.stderr == ""

        shown = self._run(tmp_path, variable, "-m", "lilbee", "--help")
        assert shown.returncode == 0, shown.stderr
        assert "Usage:" in shown.stdout
        assert shown.stderr == ""

    def test_the_library_object_raises_the_one_error_type(self, tmp_path):
        probe = (
            "import sys\n"
            "from lilbee.api import Lilbee\n"
            "from lilbee.core.config import RefusedVariableError\n"
            "try:\n"
            "    Lilbee(sys.argv[1])\n"
            "except RefusedVariableError as refused:\n"
            "    print('REFUSED', refused)\n"
        )
        ran = self._run(tmp_path, "LILBEE_TOP_K", "-c", probe, str(tmp_path / "docs"))
        assert ran.returncode == 0, ran.stderr
        assert ran.stdout.splitlines() == ["REFUSED LILBEE_TOP_K = 'bogus' is not a whole number"]
        assert "Traceback" not in ran.stderr
        assert not (tmp_path / "docs").exists()

    @pytest.mark.parametrize(("key", "bad", "stored", "reason"), _REFUSED_VARIABLES)
    def test_a_valid_stored_value_does_not_stand_in(self, tmp_path, key, bad, stored, reason):
        """The twin: the same file builds once the variable is gone, with the stored value."""
        variable = f"LILBEE_{key.upper()}"
        toml = f"chunk_size = 321\n{key} = {stored}\n"
        assert _refusal_of(tmp_path, toml, **{variable: bad}) == f"{variable} = {bad!r} {reason}"
        built, warnings = _build_with(tmp_path, toml)
        assert getattr(built, key) != Config.model_fields[key].get_default(
            call_default_factory=True
        )
        assert (built.chunk_size, warnings) == (321, ())

    def test_every_refused_variable_is_named_in_the_one_line(self, tmp_path):
        assert _refusal_of(tmp_path, "", LILBEE_TOP_K="many", LILBEE_OCR="OFF") == (
            "LILBEE_TOP_K = 'many' is not a whole number; "
            "LILBEE_OCR = 'OFF' is not one of auto, all, off"
        )

    @pytest.mark.parametrize("key", list(Config.model_fields))
    def test_a_refused_variable_of_any_setting_stops_with_the_one_line(self, tmp_path, key):
        """Each setting, each hostile string: a stop names it, and exactly these settings stop.

        ``linked_roots`` is exempt: no variable sets it, so no variable can stop the load.
        """
        variable = f"LILBEE_{key.upper()}"
        refused = False
        # The crawler extra, when installed, also refuses a pattern such as "{"; the list of
        # settings that refuse must not depend on it.
        with inject_modules({"crawlberg": None}):
            for bad in _HOSTILE_ENV_VALUES:
                line = _refusal_of(tmp_path, _STORED_TOML, **{variable: bad})
                if line is None:
                    continue
                assert line.startswith(f"{variable} = {bad!r} is "), line
                assert "\n" not in line and "; " not in line.removeprefix(variable), line
                refused = True
        closed = _kind_of(Config.model_fields[key]) != _TEXT
        expected = (
            (closed and key not in _TAKES_DEFAULT_WHEN_REFUSED) or key in _OPEN_SETTINGS_THAT_REFUSE
        ) and key not in _SETTINGS_NO_VARIABLE_SETS
        assert refused == expected, key

    def test_the_stored_settings_stand_and_every_kind_has_many(self, tmp_path):
        assert _refusal_of(tmp_path, _STORED_TOML) is None
        assert len(Config.model_fields) > 150
        named = set(_OPEN_SETTINGS_THAT_REFUSE) | set(_TAKES_DEFAULT_WHEN_REFUSED)
        assert named <= set(Config.model_fields)
        kinds = [_kind_of(field) for field in Config.model_fields.values()]
        for kind in ("flag", "choice", "number", "optional number"):
            assert kinds.count(kind) > 10, kind

    def test_the_entry_point_check_raises_what_the_load_raises(self, tmp_path):
        env = {**clean_env(tmp_path), "LILBEE_TOP_K": "many"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            pytest.raises(
                RefusedVariableError, match=r"^LILBEE_TOP_K = 'many' is not a whole number$"
            ),
        ):
            refuse_environment()

    def test_the_named_exceptions_are_five_settings(self):
        assert sorted(_TAKES_DEFAULT_WHEN_REFUSED) == sorted(key for key, *_ in _FALLBACK_VARIABLES)

    @pytest.mark.parametrize(("key", "bad", "stored", "default"), _FALLBACK_VARIABLES)
    def test_a_refused_variable_of_a_named_exception_takes_the_default(
        self, tmp_path, key, bad, stored, default
    ):
        """The losing field: the stored value is valid and the variable still decides."""
        variable = f"LILBEE_{key.upper()}"
        toml = f"chunk_size = 321\n{key} = {stored}\n"
        assert _refusal_of(tmp_path, toml, **{variable: bad}) is None
        built, warnings = _build_with(tmp_path, toml, **{variable: bad})
        assert (getattr(built, key), built.chunk_size) == (default, 321)
        assert len(warnings) == 1
        assert warnings[0].startswith(f"{variable} = {bad!r} is refused (use ")
        assert warnings[0].endswith(f"; {key} uses its default")
        kept, quiet = _build_with(tmp_path, toml)
        assert getattr(kept, key) != default
        assert quiet == ()

    @pytest.mark.parametrize(("key", "bad", "stored", "default"), _FALLBACK_VARIABLES)
    def test_the_entry_point_check_passes_a_fallback_and_reports_nothing(
        self, tmp_path, caplog, key, bad, stored, default
    ):
        """The stop beside it still fires, so the check did read the environment."""
        env = {**clean_env(tmp_path), f"LILBEE_{key.upper()}": bad}
        with mock.patch.dict(os.environ, env, clear=True), caplog.at_level("WARNING"):
            refuse_environment()
            os.environ["LILBEE_TOP_K"] = "many"
            with pytest.raises(
                RefusedVariableError, match=r"^LILBEE_TOP_K = 'many' is not a whole number$"
            ):
                refuse_environment()
        assert caplog.records == []

    def test_a_real_command_runs_on_a_fallback_and_prints_one_line(self, tmp_path):
        env = {
            **clean_env(tmp_path),
            "LILBEE_N_GPU_LAYERS": "all",
            "LILBEE_NO_SPLASH": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        ran = subprocess.run(
            [sys.executable, "-m", "lilbee", "--json", "status"],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=120,
        )
        assert ran.returncode == 0, ran.stderr
        assert "error" not in json.loads(ran.stdout)
        assert [line for line in ran.stderr.splitlines() if "N_GPU_LAYERS" in line] == [
            "LILBEE_N_GPU_LAYERS = 'all' is refused (use a whole number, cpu or auto); "
            "n_gpu_layers uses its default"
        ]

    def test_the_entry_point_check_passes_a_valid_environment(self, tmp_path):
        env = {**clean_env(tmp_path), "LILBEE_TOP_K": "7", "LILBEE_OCR": " "}
        with mock.patch.dict(os.environ, env, clear=True):
            refuse_environment()

    def test_the_import_time_load_leaves_the_stop_to_the_entry_point(self, tmp_path):
        """The load behind --help: it builds, with nothing from the refused variable."""
        built, warnings = _build_with(tmp_path, "top_k = 7\n", LILBEE_TOP_K="many")
        assert (built.top_k, warnings) == (7, ())

    def test_a_stale_model_ref_in_a_variable_stops(self, tmp_path):
        line = _refusal_of(
            tmp_path, f'chat_model = "{_SAMPLE_CHAT_REF}"\n', LILBEE_CHAT_MODEL="qwen3:0.6b"
        )
        assert line is not None
        assert line.startswith("LILBEE_CHAT_MODEL = 'qwen3:0.6b' is refused (")

    @pytest.mark.parametrize(
        ("key", "raw", "loaded"),
        [("fts_language", "german", FtsLanguage.GERMAN), ("chat_mode", "CHAT", ChatMode.CHAT)],
    )
    def test_a_value_the_field_normalizes_is_kept(self, tmp_path, key, raw, loaded):
        built, warnings = _build_with(tmp_path, "top_k = 7\n", **{f"LILBEE_{key.upper()}": raw})
        assert getattr(built, key) is loaded
        assert built.top_k == 7
        assert warnings == ()
        assert _refusal_of(tmp_path, "top_k = 7\n", **{f"LILBEE_{key.upper()}": raw}) is None

    @pytest.mark.parametrize(
        ("variable", "key", "stored", "loaded"),
        [
            ("LILBEE_OCR", "ocr", '"off"', OcrMode.OFF),
            ("LILBEE_TOP_K", "top_k", "7", 7),
            ("LILBEE_AUTO_SYNC", "auto_sync", "false", False),
        ],
    )
    @pytest.mark.parametrize("blank", ["", "  ", "\t"])
    def test_a_blank_variable_is_unset(self, tmp_path, variable, key, stored, loaded, blank):
        """The losing field: config.toml sets the key, so an unset variable shows it."""
        toml = f"{key} = {stored}\n"
        assert _refusal_of(tmp_path, toml, **{variable: blank}) is None
        built, warnings = _build_with(tmp_path, toml, **{variable: blank})
        assert getattr(built, key) == loaded
        assert warnings == ()

    def test_a_blank_variable_still_clears_a_model_role(self, tmp_path):
        built, warnings = _build_with(
            tmp_path, f'vision_model = "{_SAMPLE_VISION_REF}"\n', LILBEE_VISION_MODEL="  "
        )
        assert built.vision_model == ""
        assert warnings == ()


class TestEnvValue:
    """What one variable holds, asked outside a load."""

    @pytest.mark.parametrize(
        ("key", "raw", "value"),
        [
            ("top_k", "7", "7"),
            ("top_k", "many", "many"),
            ("top_k", " ", None),
            ("vision_model", "", ""),
        ],
    )
    def test_it_is_the_raw_value_or_none(self, monkeypatch, key, raw, value):
        monkeypatch.setenv(f"LILBEE_{key.upper()}", raw)
        assert env_value(key) == value

    def test_an_unset_variable_is_none(self, monkeypatch):
        monkeypatch.delenv("LILBEE_TOP_K", raising=False)
        assert env_value("top_k") is None

    def test_a_service_only_field_reads_no_variable(self, monkeypatch):
        monkeypatch.setenv("LILBEE_SERVER_PRESETS", "[]")
        assert env_value("server_presets") is None


class TestServerPresetFields:
    """The stored preset list and the flag for its HTTP routes."""

    def test_the_variable_does_not_set_the_list(self, monkeypatch):
        monkeypatch.setenv("LILBEE_SERVER_PRESETS", '[{"name": "x"}]')
        assert Config().server_presets is None

    @pytest.mark.parametrize(
        ("value", "text"),
        [
            ("[]", "[]"),
            (None, None),
            ([{"api_key": "k"}], '[{"api_key": "k"}]'),
            (7, "7"),
        ],
    )
    def test_any_toml_type_becomes_text(self, value, text):
        assert Config(server_presets=value).server_presets == text

    def test_a_toml_date_in_the_list_becomes_text(self):
        value = [{"name": "x", "since": datetime.date(2026, 1, 2)}]
        assert (
            Config(server_presets=value).server_presets == '[{"name": "x", "since": "2026-01-02"}]'
        )

    def test_no_repr_of_the_config_holds_the_list(self):
        assert "SENTINEL" not in repr(Config(server_presets="SENTINEL"))

    def test_the_flag_is_off_by_default(self, monkeypatch):
        monkeypatch.delenv("LILBEE_ALLOW_HTTP_ENGINES", raising=False)
        assert Config().allow_http_engines is False

    def test_the_variable_turns_the_flag_on(self, monkeypatch):
        monkeypatch.setenv("LILBEE_ALLOW_HTTP_ENGINES", "1")
        assert Config().allow_http_engines is True


class TestLoadWarningsAreLoggedOncePerProcessTree:
    """A load warning reaches the log once, however many loads and children repeat it."""

    _WARNING = "config.toml: top_k = 'many' is not a whole number; top_k uses its default"

    def test_a_second_load_collects_the_warning_and_does_not_log_it_again(self, tmp_path, caplog):
        from lilbee.core.config.model import _build_cfg

        (tmp_path / "config.toml").write_text(
            'top_k = "many"\nchunk_size = 321\n', encoding="utf-8"
        )
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"),
        ):
            first = _build_cfg()
            second = _build_cfg()
        assert first[1] == second[1] == (self._WARNING,)
        assert [record.getMessage() for record in caplog.records] == [self._WARNING]

    def test_a_different_warning_is_still_logged(self, tmp_path, caplog):
        from lilbee.core.config.model import _build_cfg

        path = tmp_path / "config.toml"
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level("WARNING", logger="lilbee.core.config.load_warnings"),
        ):
            path.write_text('top_k = "many"\n', encoding="utf-8")
            _build_cfg()
            path.write_text('top_k = "lots"\n', encoding="utf-8")
            _build_cfg()
        assert [record.getMessage() for record in caplog.records] == [
            self._WARNING,
            "config.toml: top_k = 'lots' is not a whole number; top_k uses its default",
        ]

    def test_a_child_process_does_not_print_the_warning_again(self, tmp_path):
        (tmp_path / "config.toml").write_text(
            'top_k = "many"\nchunk_size = 321\n', encoding="utf-8"
        )
        child = (
            "from lilbee.core.config import cfg, load_warnings; "
            "print(len(load_warnings), cfg.chunk_size)"
        )
        parent = (
            "import subprocess, sys\n"
            "from lilbee.core.config import cfg, load_warnings\n"
            f"done = subprocess.run([sys.executable, '-c', {child!r}],"
            " capture_output=True, text=True)\n"
            "print(len(load_warnings), cfg.chunk_size, done.stdout.strip(), repr(done.stderr))\n"
        )
        env = {**clean_env(tmp_path), "PYTHONIOENCODING": "utf-8"}
        done = subprocess.run(
            [sys.executable, "-c", parent],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.split() == ["1", "321", "1", "321", "''"]
        assert done.stderr.splitlines() == [self._WARNING]

    def test_the_import_exports_the_logged_marks_for_a_child(self, tmp_path):
        """Running the module again, as an import does, publishes the marks it logged."""
        import importlib.util

        from lilbee.core.config import model
        from lilbee.core.config.load_warnings import SHOWN_ENV_VAR, shown_marks, warn_on_load

        warn_on_load(self._WARNING)
        env = {**clean_env(tmp_path), "LILBEE_NO_SPLASH": "1"}
        name = "lilbee.core.config.model_again"
        spec = importlib.util.spec_from_file_location(name, model.__file__)
        assert spec is not None and spec.loader is not None
        again = importlib.util.module_from_spec(spec)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.dict(sys.modules, {name: again}),
        ):
            spec.loader.exec_module(again)
            assert os.environ[SHOWN_ENV_VAR] == shown_marks()
        assert shown_marks()

    @pytest.mark.parametrize("args", [("status",), ("--json", "status")])
    def test_a_real_command_prints_the_warning_once(self, tmp_path, args):
        """The command reads its own config.toml twice, at import and when it sets the root."""
        (tmp_path / "config.toml").write_text(
            'top_k = "many"\nchunk_size = 321\n', encoding="utf-8"
        )
        env = {**clean_env(tmp_path), "LILBEE_NO_SPLASH": "1", "PYTHONIOENCODING": "utf-8"}
        done = subprocess.run(
            [sys.executable, "-m", "lilbee", *args],
            env=env,
            capture_output=True,
            encoding="utf-8",
            timeout=120,
        )
        assert done.returncode == 0, done.stderr
        assert [line for line in done.stderr.splitlines() if "top_k" in line] == [self._WARNING]


class TestChatCtxTargetDefault:
    def test_explicit_env_var_wins_over_scaling(self, tmp_path):
        env = clean_env(tmp_path)
        env["LILBEE_CHAT_N_CTX_TARGET"] = "32768"
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch(
                "lilbee.core.system._read_total_memory_bytes",
                return_value=4 * 1024**3,  # tiny host
            ),
        ):
            c = Config()
        assert c.chat_n_ctx_target == 32768

    def test_default_scales_with_host_ram(self, tmp_path):
        env = clean_env(tmp_path)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch(
                "lilbee.core.system._read_total_memory_bytes",
                return_value=48 * 1024**3,  # 32-64 GiB tier
            ),
        ):
            c = Config()
        assert c.chat_n_ctx_target == 16384

    def test_default_floors_on_small_host(self, tmp_path):
        env = clean_env(tmp_path)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch(
                "lilbee.core.system._read_total_memory_bytes",
                return_value=8 * 1024**3,
            ),
        ):
            c = Config()
        assert c.chat_n_ctx_target == 8192


class TestEngineKnobValidators:
    """The tri-state engine knobs accept string aliases from env/config."""

    def test_flash_attention_auto_is_none(self):
        with mock.patch.dict(os.environ, {"LILBEE_FLASH_ATTENTION": "auto"}):
            assert Config().flash_attention is None

    def test_n_gpu_layers_cpu_alias_is_zero(self):
        # Call the before-validator directly: the env source coerces int-typed
        # fields before the validator runs, so "cpu" must be exercised here.
        assert Config._parse_n_gpu_layers("cpu") == 0

    def test_n_gpu_layers_auto_alias_is_none(self):
        assert Config._parse_n_gpu_layers("auto") is None


class TestActiveConfigScope:
    """``config_scope`` binds a Config for the block; ``active_config`` reads it."""

    def test_active_config_defaults_to_global(self):
        from lilbee.core.config import active_config, cfg

        assert active_config() is cfg

    def test_config_scope_binds_and_restores(self, tmp_path):
        from lilbee.core.config import active_config, cfg, config_scope

        scoped = cfg.model_copy(update={"data_root": tmp_path})
        with config_scope(scoped):
            assert active_config() is scoped
        assert active_config() is cfg


class TestValidateOcrTimeout:
    """validate_ocr_timeout mirrors the ocr_timeout field's own ge=0.0 bound,
    the rule the CLI already applies through a direct cfg.ocr_timeout assignment."""

    def test_negative_raises(self):
        with pytest.raises(ValueError, match="ocr_timeout"):
            validate_ocr_timeout(-5.0)

    def test_non_numeric_raises(self):
        with pytest.raises(ValueError, match="ocr_timeout"):
            validate_ocr_timeout("abc")

    def test_zero_is_valid(self):
        validate_ocr_timeout(0.0)

    def test_huge_is_valid(self):
        validate_ocr_timeout(1e18)

    def test_none_is_valid(self):
        validate_ocr_timeout(None)

    def test_does_not_mutate_the_active_config(self):
        scoped = cfg.model_copy(update={"ocr_timeout": 42.0})
        with config_scope(scoped):
            with pytest.raises(ValueError):
                validate_ocr_timeout(-5.0)
            assert scoped.ocr_timeout == 42.0


class TestBoolVocabularyMatchesPydantic:
    """parse_bool must accept what pydantic accepts for the same settings object.

    Every other bool field on Config is coerced by pydantic, which takes
    on/off/y/n/t/f as well. The narrower hand-rolled vocabulary made the same
    env spelling mean different things on different fields.
    """

    @pytest.mark.parametrize("raw", ["on", "y", "t", "true", "1", "yes", "ON", " on "])
    def test_truthy_spellings(self, raw):
        from lilbee.core.config.parsing import parse_bool

        assert parse_bool(raw) is True

    @pytest.mark.parametrize("raw", ["off", "n", "f", "false", "0", "no", "OFF", " off "])
    def test_falsy_spellings(self, raw):
        from lilbee.core.config.parsing import parse_bool

        assert parse_bool(raw) is False

    def test_unknown_spelling_still_raises(self):
        from lilbee.core.config.parsing import parse_bool

        with pytest.raises(ValueError, match="Invalid boolean"):
            parse_bool("maybe")


class TestCrawlExclusionsMatchWholeSegments:
    """The exclusion patterns are regexes against the whole URL, not globs.

    Bare path prefixes therefore matched longer words and silently dropped
    legitimate content pages from a crawl.
    """

    @staticmethod
    def _excluded(url: str) -> bool:
        import re

        from lilbee.core.config.defaults import _AUTH_EXCLUDE, _ECOMMERCE_EXCLUDE

        return any(re.search(p, url) for p in _AUTH_EXCLUDE + _ECOMMERCE_EXCLUDE)

    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/cartography/maps",
            "https://example.com/accounting/gaap",
            "https://example.com/professional-services",
            "https://example.com/registers-of-companies",
        ],
    )
    def test_content_pages_are_not_excluded(self, url):
        assert not self._excluded(url)

    @pytest.mark.parametrize(
        "url",
        [
            "https://docs.example/docs/payments/checkout",
            "http://host/v/order",
            "https://x/guides/login",
            "https://docs.example/api/account",
            "https://docs.example/en/latest/profile/",
            "https://docs.example/search?q=/cart",
            "https://docs.example/page#/login",
        ],
    )
    def test_a_generic_name_below_the_first_path_segment_is_not_excluded(self, url):
        assert not self._excluded(url)

    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/cart",
            "https://example.com/cart/",
            "https://example.com/cart?step=1",
            "https://example.com/checkout/step1",
            "https://example.com/login",
            "https://example.com/my-account/orders",
            "https://shop.example/cart/items",
            "http://user:secret@shop.example:8080/orders/7",  # pragma: allowlist secret
            "https://shop.example/account#details",
        ],
    )
    def test_transactional_and_auth_urls_are_still_excluded(self, url):
        assert self._excluded(url)


class TestFtsLanguage:
    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("German", "German"),
            ("german", "German"),
            ("GERMAN", "German"),
            ("gErMaN", "German"),
            ("  german  ", "German"),
            ("\tenglish\n", "English"),
            ("tamil", "Tamil"),
        ],
    )
    def test_normalizes_case_and_padding(self, given, expected):
        """Every casing and padding the field accepted before is still accepted."""
        assert Config(fts_language=given).fts_language == expected

    @pytest.mark.parametrize("given", ["Klingon", "", "   ", "en", "Englsh", None, 123])
    def test_rejects_anything_outside_the_value_set(self, given):
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            Config(fts_language=given)

    def test_rejects_unsupported_language(self):
        # A bad name would otherwise fail FTS index creation quietly and
        # hybrid search would silently degrade to vector-only.
        from pydantic import ValidationError

        with pytest.raises(ValidationError, match="fts_language must be one of"):
            Config(fts_language="Klingon")


def _numeric_field_names() -> list[str]:
    names = []
    for name, info in Config.model_fields.items():
        parts = [
            a for a in (get_args(info.annotation) or (info.annotation,)) if a is not type(None)
        ]
        if parts and all(a in (int, float) for a in parts):
            names.append(name)
    return names


class TestANumberFieldRefusesABool:
    def test_the_census_finds_the_number_fields(self) -> None:
        assert len(_numeric_field_names()) > 50

    @pytest.mark.parametrize("name", _numeric_field_names())
    @pytest.mark.parametrize("flag", [True, False])
    def test_a_number_field_refuses_true_and_false(self, name, flag) -> None:
        with pytest.raises(
            ValidationError,
            match=r"use a number, not true or false|not a page number|use a whole number",
        ):
            Config(**{name: flag})
        assert refusal_sentence(name, flag).startswith(f"{name} = ")

    @pytest.mark.parametrize(
        ("name", "text", "expected"),
        [("num_ctx", "4096", 4096), ("temperature", "0.7", 0.7), ("seed", "3", 3), ("top_k", 7, 7)],
    )
    def test_a_number_field_still_takes_a_number_and_its_text(self, name, text, expected) -> None:
        assert getattr(Config(**{name: text}), name) == expected

    @pytest.mark.parametrize("name", ["temperature", "top_p", "repeat_penalty", "top_k_sampling"])
    def test_a_blank_optional_number_is_still_unset(self, name) -> None:
        assert getattr(Config(**{name: ""}), name) is None

    def test_a_bool_field_still_takes_a_bool(self) -> None:
        assert Config(cpu_moe=True).cpu_moe is True


class TestAnyOtherTypeIsRefusedWithTheKey:
    @pytest.mark.parametrize("bad", [True, False, 1.9, [1], {}])
    def test_n_gpu_layers_refuses_a_bool_a_fraction_and_a_collection(self, bad) -> None:
        with pytest.raises(ValidationError, match="use a whole number, cpu or auto"):
            Config(n_gpu_layers=bad)
        assert refusal_sentence("n_gpu_layers", bad).startswith("n_gpu_layers = ")

    def test_n_gpu_layers_takes_a_whole_float(self) -> None:
        assert Config(n_gpu_layers=2.0).n_gpu_layers == 2

    @pytest.mark.parametrize("bad", [True, False, 1.9, 2.0, [], [1], ["a"], {}, {"a": 1}, [0, 1]])
    def test_gpu_devices_refuses_a_bool_a_float_and_a_collection(self, bad) -> None:
        with pytest.raises(ValidationError, match="GPU indexes"):
            Config(gpu_devices=bad)
        assert refusal_sentence("gpu_devices", bad).startswith("gpu_devices = ")

    @pytest.mark.parametrize(("given", "expected"), [(0, "0"), (2, "2"), ("0,1", "0,1")])
    def test_gpu_devices_takes_an_index_or_its_text(self, given, expected) -> None:
        assert Config(gpu_devices=given).gpu_devices == expected

    @pytest.mark.parametrize(
        "key", ["flash_attention", "semantic_chunking", "n_gpu_layers", "gpu_devices"]
    )
    def test_a_refused_load_value_is_dropped_by_the_load_path(self, key) -> None:
        reasons = _refusals(Config, {key: [1]})
        assert key in reasons
        assert "is not a value it accepts" not in reasons[key]


class TestEngineIdleTtlIsNotNegative:
    @pytest.mark.parametrize("value", [0, 1, 30])
    def test_zero_and_more_are_accepted(self, value) -> None:
        assert Config(engine_idle_ttl_minutes=value).engine_idle_ttl_minutes == value

    @pytest.mark.parametrize("value", [-1, "-1"])
    def test_a_negative_value_is_refused_with_the_key(self, value) -> None:
        with pytest.raises(ValidationError, match="engine_idle_ttl_minutes"):
            Config(engine_idle_ttl_minutes=value)
        assert refusal_sentence("engine_idle_ttl_minutes", value).startswith(
            "engine_idle_ttl_minutes = "
        )

    def test_a_negative_variable_stops_the_command_and_names_the_variable(self, tmp_path) -> None:
        env = {**clean_env(tmp_path), "LILBEE_ENGINE_IDLE_TTL_MINUTES": "-1"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            pytest.raises(RefusedVariableError, match="LILBEE_ENGINE_IDLE_TTL_MINUTES = '-1'"),
        ):
            Config()

    def test_a_negative_value_in_config_toml_takes_the_default_and_warns(
        self, tmp_path, caplog
    ) -> None:
        (tmp_path / "config.toml").write_text("engine_idle_ttl_minutes = -3\n", encoding="utf-8")
        with (
            mock.patch.dict(os.environ, clean_env(tmp_path), clear=True),
            caplog.at_level(logging.WARNING, logger="lilbee.core.config"),
        ):
            c = Config()
        assert c.engine_idle_ttl_minutes == Config.model_fields["engine_idle_ttl_minutes"].default
        assert any("engine_idle_ttl_minutes" in rec.message for rec in caplog.records)
