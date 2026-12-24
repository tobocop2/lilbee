"""What lilbee remembers about a model file, after the file or the reader tool is repaired."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.providers import gguf_meta
from lilbee.providers.fleet import provider as prov_mod
from lilbee.providers.fleet import tool_install
from lilbee.providers.fleet.binary import EngineTool
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.mistral import MISTRAL
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import WorkerRole

_GOOD = json.dumps(
    {
        "header": {
            "metadataKV": [
                {"key": "general.architecture", "valueType": 8, "value": "llama"},
                {"key": "general.sampling.temp", "valueType": 6, "value": 0.05},
            ]
        },
        "modelParameters": 1_500_000_000,
    }
)
_OTHER = json.dumps(
    {
        "header": {
            "metadataKV": [
                {"key": "general.architecture", "valueType": 8, "value": "llama"},
                {"key": "general.sampling.temp", "valueType": 6, "value": 0.9},
            ]
        },
        "modelParameters": 70_000_000_000,
    }
)
_READ = {
    "architecture": "llama",
    "sampling_temperature": "0.05",
    "parameter_count": "1500000000",
}


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch, tmp_path):
    """A process that has read nothing, with its own cache dir."""
    monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(gguf_meta, "_METADATA_CACHE", {})
    monkeypatch.setattr(gguf_meta, "_parser_search", gguf_meta._ParserSearch())
    gguf_meta.forget_failed_runs()


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + b"x" * 28)
    return path


class _Tool:
    """A stand-in reader tool: the program file that resolves, and what each run does."""

    def __init__(self, monkeypatch, tmp_path: Path) -> None:
        self.path = tmp_path / "gguf-parser"
        self.starts = 0
        self.limits: dict[str, object] = {}
        self.answer: object = (_GOOD, 0)
        self.install(b"first")
        monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: self.path)
        monkeypatch.setattr("lilbee.providers.fleet.binary.present_helper", lambda _tool: self.path)
        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", self._run)

    def install(self, content: bytes) -> None:
        self.path.write_bytes(content)

    def _run(self, *args, **kwargs):
        self.starts += 1
        self.limits = kwargs
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
def tool(monkeypatch, tmp_path: Path) -> _Tool:
    return _Tool(monkeypatch, tmp_path)


def _new_process() -> None:
    gguf_meta._METADATA_CACHE.clear()
    gguf_meta.forget_failed_runs()


_FAILURES = [
    pytest.param(("", 1), id="exits-with-an-error"),
    pytest.param(("not json", 0), id="prints-no-json"),
    pytest.param(("{}", 0), id="prints-no-header"),
    pytest.param(("[]", 0), id="prints-a-list"),
    pytest.param(OSError("cannot start"), id="cannot-start"),
    pytest.param(subprocess.TimeoutExpired("gguf-parser", 60), id="times-out"),
]


@pytest.mark.parametrize("failure", _FAILURES)
def test_a_repaired_tool_is_asked_again(model, tool, failure) -> None:
    tool.answer = failure
    assert gguf_meta.read_gguf_metadata(model) is None
    tool.install(b"a repaired program")
    tool.answer = (_GOOD, 0)
    assert gguf_meta.read_gguf_metadata(model) == _READ


@pytest.mark.parametrize("failure", _FAILURES)
def test_a_new_process_asks_about_a_file_that_failed(model, tool, failure) -> None:
    tool.answer = failure
    assert gguf_meta.read_gguf_metadata(model) is None
    _new_process()
    tool.answer = (_GOOD, 0)
    assert gguf_meta.read_gguf_metadata(model) == _READ


@pytest.mark.parametrize("failure", _FAILURES)
def test_the_same_tool_is_not_started_again_on_a_file_it_failed_on(model, tool, failure) -> None:
    tool.answer = failure
    for _ in range(3):
        assert gguf_meta.read_gguf_metadata(model) is None
    assert tool.starts == 1


def test_a_run_of_the_tool_has_a_time_limit(model, tool) -> None:
    gguf_meta.read_gguf_metadata(model)
    assert (tool.limits["timeout_s"], tool.limits["kill_wait_s"]) == (60.0, 5.0)


def test_an_unchanged_file_starts_the_tool_once(model, tool) -> None:
    for _ in range(3):
        assert gguf_meta.read_gguf_metadata(model) == _READ
    gguf_meta._METADATA_CACHE.clear()
    assert gguf_meta.read_gguf_metadata(model) == _READ
    assert tool.starts == 1


@pytest.mark.parametrize("new_process", [False, True], ids=["same-process", "new-process"])
def test_a_file_that_may_be_opened_again_is_read(monkeypatch, model, tool, new_process) -> None:
    real_open = Path.open

    def refused(self, *args, **kwargs):
        if self == model:
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    with monkeypatch.context() as denied:
        denied.setattr(Path, "open", refused)
        assert gguf_meta.read_gguf_metadata(model) is None
    if new_process:
        _new_process()
    assert gguf_meta.read_gguf_metadata(model) == _READ


def test_an_empty_answer_saved_by_the_previous_format_is_not_used(monkeypatch, model, tool) -> None:
    stat = model.stat()
    key = (str(model), stat.st_mtime_ns, stat.st_size)
    with monkeypatch.context() as previous:
        previous.setattr(gguf_meta, "_DISK_CACHE_VERSION", 8)
        gguf_meta._disk_cache_store(key, None)
    assert gguf_meta.read_gguf_metadata(model) == _READ


def test_a_saved_read_without_the_projector_type_is_not_used(monkeypatch, model, tool) -> None:
    stat = model.stat()
    key = (str(model), stat.st_mtime_ns, stat.st_size)
    with monkeypatch.context() as previous:
        previous.setattr(gguf_meta, "_DISK_CACHE_VERSION", 9)
        gguf_meta._disk_cache_store(key, {"architecture": "llama"})
    projector = {"key": "clip.projector_type", "valueType": 8, "value": "ldp"}
    tool.answer = (_report_with_keys([projector]), 0)
    assert gguf_meta.read_mmproj_projector_type(model) == "ldp"


def test_a_file_that_is_not_a_gguf_is_warned_about_once(tmp_path, tool, caplog) -> None:
    page = tmp_path / "login.gguf"
    page.write_bytes(b"<html>login</html>")
    for _ in range(3):
        assert gguf_meta.read_gguf_metadata(page) is None
    assert [r.message for r in caplog.records if "GGUF magic" in r.message] == [
        f"Not reading {page}: it does not start with the GGUF magic bytes"
    ]
    assert tool.starts == 0


def test_reads_at_the_same_time_try_one_download(monkeypatch, tmp_path: Path) -> None:
    models = []
    for index in range(8):
        path = tmp_path / f"m{index}.gguf"
        path.write_bytes(b"GGUF" + b"x" * 28)
        models.append(path)
    monkeypatch.setattr("lilbee.providers.fleet.binary._bundled_tool", lambda _tool: None)
    monkeypatch.setattr("lilbee.providers.fleet.binary.shutil.which", lambda _name: None)
    monkeypatch.setattr(tool_install, "_refusals", tool_install.RefusedInstalls())
    attempts: list[EngineTool] = []
    start = threading.Barrier(len(models))

    def blocked(wanted, **_kwargs):
        attempts.append(wanted)
        time.sleep(0.2)
        raise tool_install.ToolDownloadError("blocked")

    monkeypatch.setattr(tool_install, "install_tool", blocked)

    def read(path: Path):
        start.wait(timeout=10)
        return gguf_meta.read_gguf_metadata(path)

    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        assert list(pool.map(read, models)) == [None] * len(models)
    assert attempts == [EngineTool.GGUF_PARSER]


def test_a_tool_removed_after_it_failed_leaves_no_answer(monkeypatch, model, tool) -> None:
    tool.answer = ("", 1)
    assert gguf_meta.read_gguf_metadata(model) is None

    def gone() -> Path:
        raise FileNotFoundError("no gguf-parser")

    monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", gone)
    monkeypatch.setattr("lilbee.providers.fleet.binary.present_helper", lambda _tool: None)
    assert gguf_meta.read_gguf_metadata(model) is None
    assert gguf_meta.read_gguf_metadata(model, install=False) is None
    assert tool.starts == 1


def _chat_client(monkeypatch, model: Path, engine_profile=MISTRAL):
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _ref: model)
    launch = SimpleNamespace(
        role=WorkerRole.CHAT,
        model="m",
        model_id="m-0",
        token_cap=None,
        ctx=4096,
        ctx_steps=(),
        slots=1,
        rerank_mode=None,
        rerank_pair=None,
    )
    engine = SimpleNamespace(request_profile=engine_profile.request_profile)
    monkeypatch.setattr(FleetProvider, "_engine_of", lambda _self, _launch: engine)
    monkeypatch.setattr(prov_mod, "_request_timeout_s", lambda _launch: 1.0)
    monkeypatch.setattr(prov_mod, "_output_log_of", lambda *_args: None)
    monkeypatch.setattr(prov_mod.planning, "warn_when_chat_downsized", lambda _launch: None)
    provider = FleetProvider()
    swap = SimpleNamespace(
        endpoint=lambda: "http://127.0.0.1:1", log_path=Path("swap.log"), api_key=None
    )
    with provider._lock:
        provider._adopt_group(SwapGroup(WorkerRole.CHAT.value), swap, [launch])  # type: ignore[arg-type]
    (client,) = provider._clients[WorkerRole.CHAT]
    return client


def test_a_running_chat_model_takes_its_options_once_the_tool_arrives(
    monkeypatch, tmp_path, model
) -> None:
    installed: list[Path] = []

    def resolve() -> Path:
        if not installed:
            raise FileNotFoundError("no gguf-parser")
        return installed[0]

    monkeypatch.setattr("lilbee.providers.fleet.binary.resolve_gguf_parser", resolve)
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.present_helper",
        lambda _tool: installed[0] if installed else None,
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.proc.run_bounded", lambda *_args, **_kwargs: (_GOOD, 0)
    )
    monkeypatch.setattr(gguf_meta, "_installed_parser", lambda: installed[0] if installed else None)
    client = _chat_client(monkeypatch, model)
    before = client._wire_options(None, with_defaults=True)
    assert "temperature" not in before
    assert "repetition_penalty" not in before

    parser = tmp_path / "gguf-parser"
    parser.write_bytes(b"installed")
    installed.append(parser)

    after = client._wire_options(None, with_defaults=True)
    assert after["temperature"] == 0.05
    assert after["repetition_penalty"] == 1.1

    model.write_bytes(b"GGUF" + b"y" * 60)
    monkeypatch.setattr(
        "lilbee.providers.fleet.proc.run_bounded", lambda *_args, **_kwargs: (_OTHER, 0)
    )
    assert client._wire_options(None, with_defaults=True) == after


@pytest.mark.parametrize("engine_profile", [MISTRAL, LLAMA], ids=["mistral", "llama.cpp"])
@pytest.mark.parametrize("change", ["replaced", "deleted"])
def test_a_running_chat_model_keeps_its_options_when_the_file_changes(
    monkeypatch, model, tool, engine_profile, change
) -> None:
    client = _chat_client(monkeypatch, model, engine_profile)
    before = client._wire_options(None, with_defaults=True)
    assert before
    if change == "replaced":
        model.write_bytes(b"GGUF" + b"y" * 60)
        tool.answer = (_OTHER, 0)
    else:
        model.unlink()
    assert client._wire_options(None, with_defaults=True) == before
    assert tool.starts == 1


def test_a_chat_request_does_not_wait_for_an_install(monkeypatch, model, tmp_path) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.binary._bundled_tool", lambda _tool: None)
    monkeypatch.setattr("lilbee.providers.fleet.binary.shutil.which", lambda _name: None)
    monkeypatch.setattr(tool_install, "_refusals", tool_install.RefusedInstalls())
    installed: list[Path] = []
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.installed_download",
        lambda _tool: installed[0] if installed else None,
    )
    monkeypatch.setattr(
        "lilbee.providers.fleet.proc.run_bounded", lambda *_args, **_kwargs: (_GOOD, 0)
    )
    started, release = threading.Event(), threading.Event()
    attempts: list[EngineTool] = []

    def install(wanted, **_kwargs):
        attempts.append(wanted)
        if len(attempts) == 1:
            raise RuntimeError("no network")  # not a refusal, so a later read installs
        started.set()
        assert release.wait(timeout=20)
        parser = tmp_path / "gguf-parser"
        parser.write_bytes(b"installed")
        installed.append(parser)
        return parser

    monkeypatch.setattr(tool_install, "install_tool", install)
    client = _chat_client(monkeypatch, model)
    monkeypatch.setattr(gguf_meta, "_parser_search", gguf_meta._ParserSearch())
    other = tmp_path / "other.gguf"
    other.write_bytes(b"GGUF" + b"z" * 28)
    with ThreadPoolExecutor(max_workers=2) as pool:
        download = pool.submit(gguf_meta.read_gguf_metadata, other)
        try:
            assert started.wait(timeout=10)
            request = pool.submit(client._wire_options, None, with_defaults=True)
            sent = request.result(timeout=5)
            assert not download.done()
        finally:
            release.set()
        assert download.result(timeout=10) == _READ
    assert "temperature" not in sent
    assert client._wire_options(None, with_defaults=True)["temperature"] == 0.05
    assert len(attempts) == 2


def test_requests_do_not_start_the_tool_again(monkeypatch, model, tool) -> None:
    client = _chat_client(monkeypatch, model)
    for _ in range(3):
        assert client._wire_options(None, with_defaults=True)["temperature"] == 0.05
    assert tool.starts == 1


_EXPERTS = json.dumps(
    {
        "header": {"metadataKV": []},
        "tensorInfos": [{"name": "blk.0.ffn_up_exps.weight", "dimensions": [8, 6, 4]}],
    }
)


@pytest.mark.parametrize("failure", _FAILURES)
def test_reads_of_the_expert_tensors_start_a_failing_tool_once(model, tool, failure) -> None:
    tool.answer = failure
    for _ in range(5):
        assert gguf_meta.read_expert_tensor_names(model, 4) == ()
    assert tool.starts == 1


@pytest.mark.parametrize("metadata_first", [True, False], ids=["metadata", "experts"])
def test_a_failed_read_serves_the_other_read_of_the_file(model, tool, metadata_first) -> None:
    tool.answer = ("", 1)
    reads = [
        lambda: gguf_meta.read_gguf_metadata(model),
        lambda: gguf_meta.read_expert_tensor_names(model, 4),
    ]
    for read in reads if metadata_first else reversed(reads):
        assert not read()
    assert tool.starts == 1


def _replace_the_file(model: Path, tool: _Tool) -> None:
    model.write_bytes(b"GGUF" + b"y" * 40)


def _repair_the_tool(model: Path, tool: _Tool) -> None:
    tool.install(b"a repaired program")


def _run_an_install(model: Path, tool: _Tool) -> None:
    gguf_meta.forget_failed_runs()


@pytest.mark.parametrize("repair", [_replace_the_file, _repair_the_tool, _run_an_install])
def test_the_expert_tensors_are_read_again_after_a_repair(model, tool, repair) -> None:
    tool.answer = ("", 1)
    assert gguf_meta.read_expert_tensor_names(model, 4) == ()
    repair(model, tool)
    tool.answer = (_EXPERTS, 0)
    assert gguf_meta.read_expert_tensor_names(model, 4) == ("blk.0.ffn_up_exps.weight",)


_EXPERT_NAME = "blk.0.ffn_up_exps.weight"


def _report_with_keys(keys: object) -> str:
    report = {"header": {"metadataKV": keys}, "modelParameters": 1_500_000_000}
    return json.dumps(report | {"tensorInfos": json.loads(_EXPERTS)["tensorInfos"]})


_ENTRY = {"key": "general.architecture", "valueType": 8, "value": "llama"}
_TEMPERATURE = {"key": "general.sampling.temp", "valueType": 6, "value": 0.05}


@pytest.mark.parametrize(
    "keys",
    [
        pytest.param(None, id="null"),
        pytest.param(5, id="a-number"),
        pytest.param(True, id="a-boolean"),
        pytest.param("", id="an-empty-string"),
        pytest.param("keys", id="a-string"),
        pytest.param({}, id="an-empty-object"),
        pytest.param({"a": 1}, id="an-object"),
        pytest.param([None], id="only-a-null-entry"),
        pytest.param([{}, {"key": 5}], id="only-odd-entries"),
    ],
)
def test_a_report_with_a_broken_key_list_still_names_the_experts(model, tool, caplog, keys) -> None:
    tool.answer = (_report_with_keys(keys), 0)
    with caplog.at_level("WARNING", logger=gguf_meta.__name__):
        for _ in range(3):
            assert gguf_meta.read_gguf_metadata(model) is None
            assert gguf_meta.read_mmproj_projector_type(model) is None
            assert gguf_meta.read_expert_tensor_names(model, 4) == (_EXPERT_NAME,)
    assert [record.getMessage().split(" for ")[0] for record in caplog.records] == [
        "gguf-parser returned unreadable output"
    ]
    assert tool.starts == 2
    tool.install(b"a repaired program")
    tool.answer = (_GOOD, 0)
    assert gguf_meta.read_gguf_metadata(model) == _READ


@pytest.mark.parametrize(
    "odd",
    [
        pytest.param(None, id="null"),
        pytest.param(5, id="a-number"),
        pytest.param("key", id="a-string"),
        pytest.param([], id="a-list"),
        pytest.param({}, id="empty"),
        pytest.param({"valueType": 8, "value": "llama"}, id="without-a-key"),
        pytest.param({"key": None, "value": "llama"}, id="key-is-null"),
        pytest.param({"key": [], "value": "llama"}, id="key-is-a-list"),
        pytest.param({"key": 5, "value": "llama"}, id="key-is-a-number"),
    ],
)
def test_an_odd_entry_is_left_out_of_the_read(model, tool, odd) -> None:
    tool.answer = (_report_with_keys([_ENTRY, odd, _TEMPERATURE]), 0)
    assert gguf_meta.read_gguf_metadata(model) == _READ


def test_a_report_with_an_empty_key_list_is_read(model, tool, caplog) -> None:
    tool.answer = (_report_with_keys([]), 0)
    with caplog.at_level("WARNING", logger=gguf_meta.__name__):
        assert gguf_meta.read_gguf_metadata(model) is not None
    assert caplog.records == []


def _report_with_tensors(tensors: object) -> str:
    return json.dumps(json.loads(_GOOD) | {"tensorInfos": tensors})


@pytest.mark.parametrize(
    "report",
    [
        pytest.param(_report_with_tensors(None), id="null"),
        pytest.param(_GOOD, id="missing"),
        pytest.param(_report_with_tensors(["a"]), id="strings"),
        pytest.param(_report_with_tensors([{"dimensions": [8, 6, 4]}]), id="no-names"),
        pytest.param(
            _report_with_tensors([{"name": "a", "dimensions": 4}]), id="a-number-as-dimensions"
        ),
    ],
)
def test_an_unreadable_tensor_table_is_read_once(model, tool, caplog, report) -> None:
    tool.answer = (report, 0)
    with caplog.at_level("WARNING", logger=gguf_meta.__name__):
        for _ in range(5):
            assert gguf_meta.read_expert_tensor_names(model, 4) == ()
    assert len(caplog.records) == 1
    assert tool.starts == 1
    assert gguf_meta.read_gguf_metadata(model) == _READ
    assert tool.starts == 2


@pytest.mark.parametrize("repair", [_replace_the_file, _repair_the_tool, _run_an_install])
def test_an_unreadable_tensor_table_is_read_again_after_a_repair(model, tool, repair) -> None:
    tool.answer = (_report_with_tensors(None), 0)
    assert gguf_meta.read_expert_tensor_names(model, 4) == ()
    repair(model, tool)
    tool.answer = (_EXPERTS, 0)
    assert gguf_meta.read_expert_tensor_names(model, 4) == (_EXPERT_NAME,)


def test_the_projector_type_of_a_file_is_read_once(model, tool) -> None:
    projector = {"key": "clip.projector_type", "valueType": 8, "value": "ldp"}
    tool.answer = (_report_with_keys([projector]), 0)
    for _ in range(5):
        assert gguf_meta.read_mmproj_projector_type(model) == "ldp"
    gguf_meta._METADATA_CACHE.clear()
    assert gguf_meta.read_mmproj_projector_type(model) == "ldp"
    assert tool.starts == 1


def test_a_projector_type_that_is_not_text_is_left_out(model, tool) -> None:
    projector = {"key": "clip.projector_type", "valueType": 4, "value": 42}
    tool.answer = (_report_with_keys([projector]), 0)
    assert gguf_meta.read_mmproj_projector_type(model) is None


def test_a_file_that_cannot_be_statted_is_tried_on_each_read(monkeypatch, model, tool) -> None:
    real_stat = Path.stat

    def refused(self, *args, **kwargs):
        if self == model:
            raise OSError("stat refused")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", refused)
    tool.answer = ("", 1)
    for _ in range(3):
        assert gguf_meta.read_gguf_metadata(model) is None
    assert tool.starts == 3


def test_a_read_from_the_disk_cache_is_kept_in_memory(model, tool, tmp_path) -> None:
    assert gguf_meta.read_gguf_metadata(model) == _READ
    gguf_meta._METADATA_CACHE.clear()
    assert gguf_meta.read_gguf_metadata(model) == _READ
    entries = list((tmp_path / "cache").rglob("*.json"))
    assert entries
    for entry in entries:
        entry.write_text(json.dumps({"metadata": None}), encoding="utf-8")
    assert gguf_meta.read_gguf_metadata(model) == _READ
