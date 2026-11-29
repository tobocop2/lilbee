"""GET /api/engines/choices reads the stored engine choices, as the service holds them."""

from __future__ import annotations

import json

import pytest

from lilbee.app import engine_service
from lilbee.app.engine_choice import stored_choices
from lilbee.core.config import cfg
from lilbee.core.config.enums import EngineSetting
from tests._engine_model_routes import OTHER_REF, rest
from tests.test_engine_surfaces import _isolated  # noqa: F401


def test_the_choices_start_empty() -> None:
    assert rest("GET", "/api/engines/choices") == (
        200,
        {"preferred_engine": "auto", "models": {}},
    )


def test_the_choices_equal_what_the_service_stored_after_a_write_and_a_prefer() -> None:
    body = {"model": OTHER_REF, "engine": "llama.cpp"}
    assert rest("PUT", "/api/engines/models", body)[0] == 200
    assert engine_service.prefer("llama.cpp") == "llama.cpp"
    code, answer = rest("GET", "/api/engines/choices")
    assert code == 200
    assert answer == {
        "preferred_engine": str(cfg.preferred_engine),
        "models": stored_choices(cfg.engine_choices),
    }
    assert answer == {"preferred_engine": "llama.cpp", "models": {OTHER_REF: "llama.cpp"}}
    assert engine_service.engine_choices() == ("llama.cpp", {OTHER_REF: "llama.cpp"})


def test_unreadable_stored_choices_read_as_none() -> None:
    cfg.engine_choices = "not json"
    cfg.preferred_engine = EngineSetting.AUTO
    assert rest("GET", "/api/engines/choices") == (
        200,
        {"preferred_engine": "auto", "models": {}},
    )


def test_the_config_route_still_omits_both_keys() -> None:
    cfg.engine_choices = json.dumps({OTHER_REF: "llama.cpp"})
    cfg.preferred_engine = EngineSetting("llama.cpp")
    code, answer = rest("GET", "/api/config")
    assert code == 200
    text = json.dumps(answer)
    assert "engine_choices" not in text
    assert "preferred_engine" not in text


@pytest.mark.parametrize("flag", [True, False])
def test_the_choices_stay_open_whatever_the_flag_says(flag: bool) -> None:
    cfg.allow_http_engines = flag
    assert rest("GET", "/api/engines/choices")[0] == 200
