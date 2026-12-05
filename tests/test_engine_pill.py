"""A model name shows without its format qualifier, and an engine shows as one pill."""

from __future__ import annotations

from lilbee.catalog import display_label_for_ref
from lilbee.catalog.refs import without_format
from lilbee.cli.tui import engine_mark as marks
from lilbee.providers.fleet.engines.base import EngineName

MLX_REF = "mlx-community/Qwen3-4B-4bit#mlx"


def test_without_format_drops_only_the_suffix() -> None:
    assert without_format(MLX_REF) == "mlx-community/Qwen3-4B-4bit"
    assert without_format("org/Model-GGUF") == "org/Model-GGUF"
    assert without_format("org/model-4bit") == "org/model-4bit"


def test_a_label_has_no_format_qualifier() -> None:
    assert "#" not in display_label_for_ref(MLX_REF)


def test_the_pill_names_the_engine_and_colours_only_the_mark() -> None:
    pill = marks.engine_pill(str(EngineName.MLX))
    assert pill.plain == f" {marks.MARK} mlx "
    spans = {pill.plain[s.start : s.end]: str(s.style) for s in pill.spans}
    assert spans[marks.MARK].startswith("$engine-mlx")
    assert marks.PILL_FILL in spans[marks.MARK]
    assert "engine-" not in spans[" "]


def test_an_unknown_engine_gets_the_muted_mark() -> None:
    pill = marks.engine_pill("nothing")
    assert pill.plain == f" {marks.MARK} nothing "


def test_the_fleet_name_has_no_format_qualifier() -> None:
    from lilbee.cli.tui.widgets.fleet_body import _clean_model_name

    assert _clean_model_name(MLX_REF) == "Qwen3-4B-4bit"


def test_the_fleet_engine_cell_is_the_pill() -> None:
    from lilbee.cli.tui.widgets.fleet_body import _engine_cell, _RoleEdit
    from lilbee.providers.roles import WorkerRole

    edit = _RoleEdit(WorkerRole.CHAT, "org/m", set(), 1, engine="mlx")
    assert _engine_cell(edit) == marks.engine_pill("mlx")
