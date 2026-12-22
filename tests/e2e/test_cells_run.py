"""The driver runs an engine cell end to end against a stand-in lilbee and writes its cell.json."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests._reserved_port import reserved_port
from tests.e2e import cells
from tests.e2e.driver import StepFailure, run_scenario
from tests.e2e.fake_install import fake_install
from tests.e2e.scenarios import Scenario, load_scenarios

needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux is not installed")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in lilbee is a script")
HEAD = "0123456789abcdef0123456789abcdef01234567"
PATHS = {"config-start", "env-start", "restart", "sync-answer", "ask-serve"}


OTHER_ENGINE = "an engine beside llama.cpp"


@pytest.fixture(autouse=True)
def serve_port(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The cells of one test serve on a reserved port."""
    with reserved_port() as port:
        monkeypatch.setattr(cells, "SERVE_PORT", port)
        yield


def _scenario(scenario_id: str) -> Scenario:
    return next(s for s in load_scenarios() if s.id == scenario_id)


def _a_cell_on_another_chat_engine() -> Scenario:
    """The first linux-cpu cell on a chat engine that is not llama.cpp.

    A host whose cells all run llama.cpp for chat skips the test.
    """
    for scenario in load_scenarios():
        if (
            scenario.host == "linux-cpu"
            and scenario.recipe
            and scenario.engines["chat"] != "llama.cpp"
        ):
            return scenario
    pytest.skip("no linux-cpu cell runs a chat engine beside llama.cpp")


def _cell_json(out: Path, scenario: Scenario) -> dict:
    folder = out / scenario.id.replace(":", "_")
    return json.loads((folder / "cell.json").read_text(encoding="utf-8"))


@needs_tmux
@posix_only
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "scenario_id",
    [
        OTHER_ENGINE,
        "linux-cpu:mistral.rs:cpu:chat",
        "linux-cpu:ovms:cpu:chat",
        "linux-cpu:tei:cpu:rerank",
        "linux-cpu:ovms:cpu:vision",
    ],
)
def test_a_cell_passes_its_five_paths_and_records_what_the_product_reported(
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
    assert cell["terminal"] == ("pty" if sys.platform == "win32" else "tmux")
    assert cell["roles"] == {
        role: {"engine": engine, "model": cells.model_ref(engine, scenario.models[role])}
        for role, engine in scenario.engines.items()
    }
    assert len(cell["screen_hash"]) == len(hashlib.sha256().hexdigest())
    screen = (out / scenario.id.replace(":", "_") / "config-start" / "1.screen.txt").read_text(
        encoding="utf-8"
    )
    assert hashlib.sha256(screen.encode("utf-8")).hexdigest() == cell["screen_hash"]


def test_the_five_path_test_runs_a_chat_cell_of_every_linux_cpu_engine() -> None:
    needed = {
        scenario.engines["chat"]
        for scenario in load_scenarios()
        if scenario.host == "linux-cpu"
        and scenario.recipe
        and scenario.engines["chat"] != "llama.cpp"
    }
    assert needed >= {"ik_llama.cpp", "mistral.rs", "ovms"}
    marks = test_a_cell_passes_its_five_paths_and_records_what_the_product_reported.pytestmark
    (scenario_ids,) = [mark.args[1] for mark in marks if mark.name == "parametrize"]
    scenarios = [
        _a_cell_on_another_chat_engine() if scenario_id == OTHER_ENGINE else _scenario(scenario_id)
        for scenario_id in scenario_ids
    ]
    run = {scenario.engines["chat"] for scenario in scenarios}
    assert needed - run == set()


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
        "restart",
    }
    assert {name for name, result in cell["paths"].items() if result == "pass"} == {
        "sync-answer",
        "ask-serve",
    }
    assert set(cell["failures"]) == {"config-start", "env-start", "restart"}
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
