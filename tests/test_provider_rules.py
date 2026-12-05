"""The config validators take what they need from the providers through installed rules."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.core.config import Config
from lilbee.core.provider_rules import ProviderRules, _Installed, installed
from lilbee.providers.config_rules import local_server_example_url, model_field_refusal
from lilbee.providers.fleet.placement_spec import (
    PlacementError,
    PlacementSpec,
    normalize_placement,
)
from lilbee.providers.local_servers import LOCAL_SERVERS
from lilbee.providers.local_servers.spec import LocalServerSpec
from lilbee.providers.model_ref import canonical_model_ref

_PLAIN = "org/repo/f.gguf"
_QUALIFIED = f"{_PLAIN}#gguf"


def _fake_rules(**changes: object) -> ProviderRules:
    base = ProviderRules(
        canonical_model_ref=lambda ref: f"canon:{ref}",
        model_field_refusal=lambda field, ref: None,
        normalize_placement=lambda value: f"placement:{value}",
        local_server_example_url=lambda field: f"example-for:{field}",
    )
    return ProviderRules(**{**base.__dict__, **changes})


class TestInstalledRules:
    def test_the_installed_rules_drop_the_gguf_qualifier_from_a_ref(self) -> None:
        assert installed().canonical_model_ref(_QUALIFIED) == _PLAIN

    def test_a_config_built_with_the_installed_rules_stores_the_plain_ref(self) -> None:
        assert Config(chat_model=_QUALIFIED).chat_model == _PLAIN

    def test_a_config_file_is_read_with_the_rules_the_package_root_installed(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "config.toml").write_text(f'chat_model = "{_QUALIFIED}"\n', encoding="utf-8")
        probe = (
            "import lilbee._provider_rules as root, lilbee.core.config as c; "
            "from lilbee.core.provider_rules import installed; "
            "print(c.cfg.chat_model); "
            "print(installed().canonical_model_ref is root._canonical_model_ref)"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "LILBEE_DATA": str(tmp_path)},
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == [_PLAIN, "True"]

    def test_reading_with_no_rules_installed_names_the_fix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_Installed, "rules", None)
        with pytest.raises(RuntimeError, match="No provider rules are installed"):
            installed()


class TestValidatorsCallTheInstalledRules:
    def test_a_model_ref_takes_the_canonical_form_the_rules_give(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_Installed, "rules", _fake_rules())
        assert Config(chat_model="some/ref").chat_model == "canon:some/ref"

    def test_a_blank_model_ref_stays_blank_without_asking_the_rules(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(ref: str) -> str:
            raise AssertionError("the rules were asked about a blank ref")

        monkeypatch.setattr(_Installed, "rules", _fake_rules(canonical_model_ref=fail))
        assert Config(chat_model="  ").chat_model == ""

    def test_a_refusal_from_the_rules_is_the_error_for_that_field(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refusal(field: str, ref: str) -> str:
            return f"{field} cannot run {ref}"

        monkeypatch.setattr(_Installed, "rules", _fake_rules(model_field_refusal=refusal))
        with pytest.raises(ValueError, match="reranker_model cannot run canon:some/ref"):
            Config(reranker_model="some/ref")

    def test_placement_is_stored_as_the_rules_normalize_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_Installed, "rules", _fake_rules())
        assert Config(placement="x").placement == "placement:x"

    def test_a_bad_server_address_shows_the_example_the_rules_give(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_Installed, "rules", _fake_rules())
        with pytest.raises(ValueError, match="for example example-for:ollama_base_url"):
            Config(ollama_base_url="http://ollama:abc")


class TestProviderSideRules:
    @pytest.mark.parametrize("blank", ["", " ", "\t\n"])
    def test_a_blank_ref_stays_blank_for_the_settings_write(self, blank: str) -> None:
        assert canonical_model_ref(blank) == ""

    @pytest.mark.parametrize("spec", LOCAL_SERVERS, ids=lambda s: s.key)
    def test_each_local_server_field_gives_that_servers_default_address(
        self, spec: LocalServerSpec
    ) -> None:
        assert local_server_example_url(f"{spec.key}_base_url") == spec.default_base_url

    def test_a_bad_ollama_address_shows_the_ollama_default(self) -> None:
        with pytest.raises(ValueError, match=r"for example http://localhost:11434"):
            Config(ollama_base_url="http://ollama:abc")

    def test_a_ref_in_no_mlx_format_is_not_refused(self) -> None:
        assert model_field_refusal("chat_model", "org/Some-Model-GGUF/m-Q4_K_M.gguf") is None

    def test_normalize_placement_keeps_none_and_blank_as_none(self) -> None:
        assert normalize_placement(None) is None
        assert normalize_placement("  ") is None

    def test_normalize_placement_keeps_a_valid_json_string_as_written(self) -> None:
        text = json.dumps({"chat": {"devices": [0]}})
        assert normalize_placement(text) == text

    def test_normalize_placement_turns_a_spec_into_its_json(self) -> None:
        spec = PlacementSpec.from_json(json.dumps({"chat": {"devices": [0]}}))
        assert PlacementSpec.from_json(normalize_placement(spec) or "") == spec

    def test_normalize_placement_refuses_a_malformed_string(self) -> None:
        with pytest.raises(PlacementError):
            normalize_placement("not json")

    def test_normalize_placement_refuses_any_other_type(self) -> None:
        with pytest.raises(PlacementError, match="must be a JSON string or PlacementSpec"):
            normalize_placement(3)
