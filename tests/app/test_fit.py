"""The fit judge that every surface asks, built from the config that is active."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee.app import fit
from lilbee.app.fit import fit_judge
from lilbee.catalog.download import pick_projector
from lilbee.core.config import cfg
from lilbee.modelhub.fit_judge import FitJudge


def test_the_judge_keeps_its_answers_in_the_data_folder_and_asks_the_configured_engines(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    built: list[tuple[Path, object, object]] = []

    def _judge(folder: Path, *, engines: object, engine_of: object) -> object:
        built.append((folder, engines, engine_of))
        return FitJudge(folder, engines=engines, engine_of=engine_of)  # type: ignore[arg-type]

    monkeypatch.setattr(cfg, "data_root", tmp_path)
    monkeypatch.setattr(fit, "FitJudge", _judge)

    assert fit_judge().kept().answers == {}
    [(folder, engines, engine_of)] = built
    assert folder == tmp_path / "fit"
    book = engines.__self__  # type: ignore[attr-defined]
    assert (engines, engine_of) == (book.adapters, book.for_ref)


@pytest.mark.parametrize(
    ("names", "picked"),
    [
        (["model-Q4_K_M.gguf"], None),
        (["model.gguf", "mmproj-a-Q8_0.gguf", "mmproj-b-F16.gguf"], "mmproj-b-F16.gguf"),
        (["mmproj-b.gguf", "mmproj-a.gguf"], "mmproj-a.gguf"),
    ],
)
def test_the_projector_of_a_pull_is_the_float_one_first(
    names: list[str], picked: str | None
) -> None:
    assert pick_projector(names) == picked
