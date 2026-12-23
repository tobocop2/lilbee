"""`lilbee placement show` names the engine backend, and says what to do when it is unknown."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from lilbee.app.placement import PlacementView
from lilbee.cli import placement as cli_placement
from lilbee.cli import theme
from lilbee.cli.placement import placement_app
from lilbee.core.config import cfg
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.roles import EngineBackend


def _view(backend: EngineBackend, unanswered_engine: EngineName | None = None) -> PlacementView:
    return PlacementView(
        gpus=(),
        roles=(),
        unplaceable=(),
        manual=False,
        spec_json=None,
        engine_backend=backend,
        unanswered_engine=unanswered_engine,
    )


def _show(
    monkeypatch: pytest.MonkeyPatch,
    backend: EngineBackend,
    *,
    json_mode: bool = False,
    unanswered_engine: EngineName | None = None,
) -> str:
    view = _view(backend, unanswered_engine)
    monkeypatch.setattr(cli_placement, "get_placement", lambda: view)
    monkeypatch.setattr(cfg, "json_mode", json_mode)
    result = CliRunner().invoke(placement_app, ["show"])
    assert result.exit_code == 0
    return " ".join(result.output.split())


def test_a_cpu_host_names_its_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "Engine backend: cpu" in _show(monkeypatch, EngineBackend.CPU)


def test_an_unanswered_probe_names_its_engine_and_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _show(monkeypatch, EngineBackend.UNKNOWN, unanswered_engine=EngineName.LLAMA)
    assert "Engine backend: unknown. The device probe of llama.cpp did not answer." in out
    assert "lilbee engine install" in out


def test_an_engine_with_no_device_listing_prints_no_backend_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _show(monkeypatch, EngineBackend.UNKNOWN)
    assert "Engine backend" not in out
    assert "lilbee engine install" not in out


def test_json_output_keeps_its_shape_without_the_text_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = _show(monkeypatch, EngineBackend.CPU, json_mode=True)
    assert json.loads(out)["engine_backend"] == "cpu"
    assert "Engine backend:" not in out


@pytest.mark.parametrize(
    ("backend", "unanswered", "style"),
    [
        (EngineBackend.CPU, None, theme.MUTED),
        (EngineBackend.UNKNOWN, EngineName.LLAMA, theme.WARNING),
    ],
)
def test_the_backend_line_is_styled_by_whether_the_probe_answered(
    monkeypatch: pytest.MonkeyPatch,
    backend: EngineBackend,
    unanswered: EngineName | None,
    style: str,
) -> None:
    printed: list[tuple[object, str | None]] = []
    monkeypatch.setattr(
        type(cli_placement.console),
        "print",
        staticmethod(lambda *args, **kwargs: printed.append((args[0], kwargs.get("style")))),
    )
    cli_placement._render_view(_view(backend, unanswered))
    styles = [s for line, s in printed if "Engine backend:" in str(line)]
    assert styles == [style]
