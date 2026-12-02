"""PUT /api/engines/models stores the engine of any model, with the checks of the service."""

from __future__ import annotations

import json
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.catalog.refs import canonical_ref
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines import choice
from lilbee.providers.fleet.engines.base import EngineName
from tests._engine_model_routes import OTHER_REF, rest, stored
from tests.test_engine_embed_confirm import MODEL, library, with_openvino  # noqa: F401
from tests.test_engine_service import GGUF_REF, MLX_REF, NOT_INSTALLED
from tests.test_engine_surfaces import _isolated  # noqa: F401


def _use(model: str, engine: str, **extra: Any) -> tuple[int, Any]:
    return rest("PUT", "/api/engines/models", {"model": model, "engine": engine, **extra})


def _service_refusal(model: str, engine: str) -> str:
    with pytest.raises(engine_service.EngineRefusedError) as exc:
        engine_service.use(model, engine)
    return str(exc.value)


def test_a_write_stores_the_choice_for_a_model_no_role_uses_and_auto_removes_it() -> None:
    assert OTHER_REF not in (cfg.chat_model, cfg.embedding_model)
    assert _use(OTHER_REF, "llama.cpp") == (200, {"engine": "llama.cpp"})
    assert engine_service.saved_engine(OTHER_REF) == "llama.cpp"
    assert json.loads(str(stored("engine_choices"))) == {OTHER_REF: "llama.cpp"}
    assert _use(OTHER_REF, "auto") == (200, {"engine": "auto"})
    assert engine_service.saved_engine(OTHER_REF) is None
    assert stored("engine_choices") is None


def test_a_write_stores_the_choice_under_the_canonical_ref() -> None:
    raw = "org/repo#gguf"
    assert canonical_ref(raw) != raw
    assert _use(raw, "llama.cpp")[0] == 200
    assert json.loads(str(stored("engine_choices"))) == {canonical_ref(raw): "llama.cpp"}


def test_an_engine_that_is_not_installed_is_refused_with_the_service_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(choice.ADAPTERS, EngineName.MLX)
    expected = _service_refusal(MLX_REF, "mlx")
    assert expected == NOT_INSTALLED.format("mlx")
    assert _use(MLX_REF, "mlx") == (422, {"status_code": 422, "detail": expected})
    assert stored("engine_choices") is None


def test_an_engine_that_cannot_load_the_format_is_refused_with_the_service_text() -> None:
    expected = _service_refusal(GGUF_REF, "mlx")
    assert "cannot load the gguf format" in expected
    code, body = _use(GGUF_REF, "mlx")
    assert (code, body["detail"]) == (422, expected)
    assert stored("engine_choices") is None


def test_an_unknown_engine_and_a_blank_model_are_refused_with_the_service_text() -> None:
    for model, engine in ((GGUF_REF, "nonesuch"), ("", "llama.cpp")):
        code, body = _use(model, engine)
        assert (code, body["detail"]) == (422, _service_refusal(model, engine))
    assert stored("engine_choices") is None


@pytest.mark.usefixtures("library", "with_openvino")
def test_an_embed_engine_change_asks_with_409_then_writes_when_confirmed() -> None:
    code, answer = _use(MODEL, "openvino")
    assert code == 409
    assert answer["extra"] == {
        "code": engine_service.CONFIRM_CODE,
        "library": cfg.data_root.name,
        "documents": 3,
    }
    assert "confirm_embed_change" in answer["detail"]
    assert stored("engine_choices") is None
    assert _use(MODEL, "openvino", confirm_embed_change=True) == (200, {"engine": "openvino"})
    assert json.loads(str(stored("engine_choices"))) == {MODEL: "openvino"}


def test_a_write_is_refused_while_allow_http_engines_is_off_and_writes_nothing() -> None:
    cfg.allow_http_engines = False
    code, body = _use(OTHER_REF, "llama.cpp")
    assert (code, body["detail"]) == (409, engine_service.http_refused_message())
    assert stored("engine_choices") is None
    assert cfg.engine_choices is None
