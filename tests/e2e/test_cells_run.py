"""The driver runs an engine cell end to end against a stand-in lilbee and writes its cell.json."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.app import engine_service
from tests.e2e import cells, fake_lilbee
from tests.e2e.driver import StepFailure, run_scenario
from tests.e2e.fake_install import fake_install
from tests.e2e.scenarios import Scenario, load_scenarios
from tests.e2e.terminal import terminal_kind

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in lilbee is a script")
# Every cell serves on the same fixed port, so these tests share one xdist worker.
pytestmark = pytest.mark.xdist_group("cell-serve-port")
HEAD = "0123456789abcdef0123456789abcdef01234567"
PATHS = {"config-start", "env-start", "tui-pick", "restart", "sync-answer", "ask-serve"}


OTHER_ENGINE = "an engine the host picks"


def _scenario(scenario_id: str) -> Scenario:
    return next(s for s in load_scenarios() if s.id == scenario_id)


def _a_cell_on_another_chat_engine() -> Scenario:
    """The first linux-cpu cell on a chat engine that is not llama.cpp, listed beside others.

    The picker of the host decides: a cell whose engine it does not stop on is no cell to run
    here. A host with no such cell skips the test.
    """
    for scenario in cells.host_cells(load_scenarios()):
        ref = cells.model_ref(scenario.engines["chat"], scenario.models["chat"])
        if (
            scenario.host == "linux-cpu"
            and scenario.engines["chat"] != "llama.cpp"
            and len(cells._picker_rows(ref)) >= 2
        ):
            return scenario
    pytest.skip("the engine picker of this host stops on no other chat engine")


def test_the_stand_in_picker_lists_every_row_and_stops_only_where_the_cursor_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = [("auto", True), ("llama.cpp", True), ("ik_llama.cpp", False), ("mistral.rs", True)]
    options = [SimpleNamespace(name=name, selectable=flag) for name, flag in rows]
    monkeypatch.setattr(engine_service, "engine_options", lambda ref: options)
    fake_install(tmp_path, _scenario("linux-cpu:llama.cpp:cpu:embed"))
    sidecar = json.loads((tmp_path / "sidecar.json").read_text(encoding="utf-8"))
    assert sidecar["picker_rows"] == ["llama.cpp", "ik_llama.cpp", "mistral.rs"]
    assert sidecar["picker_order"] == ["llama.cpp", "mistral.rs"]


def test_the_stand_in_opens_its_engine_picker_on_the_listed_rows_not_the_cursor_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two rows are listed and the cursor stops on one: the picker still opens, as the product's."""
    sidecar = {
        "models": ["org/Repo-GGUF"],
        "picker_rows": ["llama.cpp", "ik_llama.cpp"],
        "picker_order": ["llama.cpp"],
    }
    (tmp_path / "sidecar.json").write_text(json.dumps(sidecar), encoding="utf-8")
    monkeypatch.setenv("FAKE_LILBEE_SIDECAR", str(tmp_path / "sidecar.json"))
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
    screen = fake_lilbee.Screen()
    keys = (fake_lilbee.F6, "\r", "/Repo\r", fake_lilbee.DOWN, "\r")
    assert all(screen.feed(key) for key in keys)
    assert json.loads((tmp_path / "fake-state.json").read_text(encoding="utf-8")) == {
        "chat_model": "org/Repo-GGUF",
        "engines": {"org/Repo-GGUF": "llama.cpp"},
    }


def _cell_json(out: Path, scenario: Scenario) -> dict:
    folder = out / scenario.id.replace(":", "_")
    return json.loads((folder / "cell.json").read_text(encoding="utf-8"))


@needs_tmux
@posix_only
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "scenario_id",
    [OTHER_ENGINE, "linux-cpu:tei:cpu:rerank", "linux-cpu:ovms:cpu:vision"],
)
def test_a_cell_passes_its_six_paths_and_records_what_the_product_reported(
    scenario_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILBEE_E2E_HEAD", HEAD)
    scenario = (
        _a_cell_on_another_chat_engine() if scenario_id == OTHER_ENGINE else _scenario(scenario_id)
    )
    install = fake_install(tmp_path, scenario)
    out = tmp_path / "out"
    run_scenario(scenario, install, out)
    cell = _cell_json(out, scenario)
    assert cell["paths"] == dict.fromkeys(PATHS, "pass")
    assert cell["failures"] == {}
    assert (cell["id"], cell["head"], cell["host_kind"]) == (scenario.id, HEAD, "linux-cpu")
    assert cell["terminal"] == terminal_kind()
    assert cell["roles"] == {
        role: {"engine": engine, "model": cells.model_ref(engine, scenario.models[role])}
        for role, engine in scenario.engines.items()
    }
    assert len(cell["screen_hash"]) == len(hashlib.sha256().hexdigest())
    screen = (out / scenario.id.replace(":", "_") / "config-start" / "1.screen.txt").read_text(
        encoding="utf-8"
    )
    assert hashlib.sha256(screen.encode("utf-8")).hexdigest() == cell["screen_hash"]


@needs_tmux
@posix_only
@pytest.mark.timeout(600)
def test_a_product_that_ignores_the_engine_choices_fails_the_paths_that_read_the_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILBEE_E2E_HEAD", HEAD)
    monkeypatch.setattr(cells, "POLL_TIMEOUT", 2.0)
    scenario = _a_cell_on_another_chat_engine()
    install = fake_install(tmp_path, scenario, ignore_choices=True)
    out = tmp_path / "out"
    engine = re.escape(scenario.engines["chat"])
    match = rf"config-start: .*role chat runs on llama.cpp, not {engine}.*after 2 s of polling"
    with pytest.raises(StepFailure, match=match):
        run_scenario(scenario, install, out)
    cell = _cell_json(out, scenario)
    assert {name for name, result in cell["paths"].items() if result == "fail"} == {
        "config-start",
        "env-start",
        "tui-pick",
        "restart",
    }
    assert {name for name, result in cell["paths"].items() if result == "pass"} == {
        "sync-answer",
        "ask-serve",
    }
    assert set(cell["failures"]) == {"config-start", "env-start", "tui-pick", "restart"}
    assert cell["roles"]["chat"]["engine"] == "llama.cpp"


@needs_tmux
@posix_only
@pytest.mark.timeout(600)
def test_a_product_that_serves_no_corpus_sources_fails_the_corpus_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LILBEE_E2E_HEAD", HEAD)
    scenario = _scenario("linux-cpu:llama.cpp:cpu:embed")
    install = fake_install(tmp_path, scenario, keywords={})
    out = tmp_path / "out"
    with pytest.raises(StepFailure, match=r"sync-answer: .*has no item with"):
        run_scenario(scenario, install, out)
    cell = _cell_json(out, scenario)
    assert cell["paths"]["sync-answer"] == "fail"
    assert cell["paths"]["ask-serve"] == "fail"
    assert "has no item with" in cell["failures"]["ask-serve"]
    assert cell["paths"]["config-start"] == "pass"
