"""GET /api/engines/rows returns the rows of the engines table, as the service builds them."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineRow, EngineState
from lilbee.core.config import cfg
from tests._engine_model_routes import rest
from tests.test_engine_surfaces import _isolated  # noqa: F401


def _row_json(row: EngineRow) -> dict[str, Any]:
    fields = asdict(row)
    fields["roles"] = list(row.roles)
    return fields


def test_the_rows_equal_the_service_rows_for_the_engines_of_this_host() -> None:
    code, body = rest("GET", "/api/engines/rows")
    rows = engine_service.engine_rows()
    assert code == 200
    assert body == {"rows": [_row_json(row) for row in rows]}
    assert {"llama.cpp", "mlx"} <= {row["engine"] for row in body["rows"]}


def test_the_rows_carry_every_state_with_its_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        EngineRow("a", EngineState.INSTALLED, "1.0", "cpu", roles=("chat",), size_bytes=9),
        EngineRow("b", EngineState.BUNDLED, backend="metal", roles=("embed", "chat")),
        EngineRow("c", EngineState.USER_INSTALLED),
        EngineRow("d", EngineState.NOT_INSTALLED, backend="cuda", download_bytes=5),
        EngineRow("e", EngineState.DIFFERS_FROM_PIN, "0.9", "cpu", size_bytes=None),
    ]
    monkeypatch.setattr(engine_service, "engine_rows", lambda *_a, **_k: rows)
    code, body = rest("GET", "/api/engines/rows")
    assert code == 200
    assert body["rows"] == [_row_json(row) for row in rows]
    assert [row["state"] for row in body["rows"]] == [
        "installed",
        "bundled",
        "user_installed",
        "not_installed",
        "differs_from_pin",
    ]
    assert body["rows"][1]["roles"] == ["embed", "chat"]
    assert body["rows"][3]["download_bytes"] == 5
    assert body["rows"][0]["size_bytes"] == 9


@pytest.mark.parametrize("flag", [True, False])
def test_the_rows_stay_open_whatever_the_flag_says(flag: bool) -> None:
    cfg.allow_http_engines = flag
    assert rest("GET", "/api/engines/rows")[0] == 200
