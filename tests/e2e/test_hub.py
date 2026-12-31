"""The recorded Hub: what it keeps, what it refuses, and how a scenario run uses it."""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import urllib.error
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import pytest

from lilbee.core.system import canonical_models_dir
from lilbee.modelhub.registry import ModelRegistry
from tests import conftest
from tests.e2e import hub, hub_store, test_scenarios_run
from tests.e2e.driver import Install
from tests.e2e.scenarios import HubSource, Scenario, Setup, load_scenarios
from tests.e2e.terminal import StepFailure

LISTING = "https://huggingface.co/api/models?search=GGUF&limit=2"
FILE_URL = "https://cas.gcp.cdn.hf.co/blob/ab?X-Amz-Signature=one"
RESOLVE_URL = "https://huggingface.co/a/b/resolve/main/m.gguf"
JUDGED_REPO, HEADER_BYTES = next(iter(hub_store.JUDGED_MODELS.items()))
JUDGED_URL = f"https://huggingface.co/{JUDGED_REPO}/resolve/main/m.gguf"
SIZES_URL = "https://huggingface.co/api/models/{}?blobs=true"
CONFIG_URL = "https://huggingface.co/a/b/resolve/main/config.json"

# Read at import, before a fixture replaces it.
BROWSERS_OF_THE_RUN = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")

# A stand-in for mitmdump: it writes the certificate and takes the port.
FAKE_PROXY = """
import socket, sys
args = sys.argv[1:]
port = int(args[args.index("--listen-port") + 1])
confdir = next(a for a in args if a.startswith("confdir=")).split("=", 1)[1]
import pathlib
pathlib.Path(confdir).mkdir(parents=True, exist_ok=True)
pathlib.Path(confdir, "mitmproxy-ca-cert.pem").write_bytes(b"THE-AUTHORITY")
server = socket.create_server(("127.0.0.1", port))
while True:
    server.accept()[0].close()
"""


def _answer(status: int = 200, body: bytes = b"[]", **headers: str) -> hub_store.Answer:
    return hub_store.Answer(status, headers, body)


def test_a_recorded_answer_is_read_back_with_only_the_kept_headers(tmp_path: Path) -> None:
    key = hub_store.request_key("GET", LISTING)
    answer = _answer(body=b"\x00row", link="<next>", **{"set-cookie": "s=1", "Content-Type": "j"})
    hub_store.save(tmp_path, key, answer)
    read = hub_store.load(tmp_path, key)
    assert read == hub_store.Answer(200, {"link": "<next>", "content-type": "j"}, b"\x00row")
    assert hub_store.load(tmp_path, hub_store.request_key("GET", LISTING + "&cursor=x")) is None


def test_a_head_request_is_not_the_get_request() -> None:
    assert hub_store.request_key("HEAD", LISTING) != hub_store.request_key("GET", LISTING)


def test_a_recorded_json_answer_drops_the_fields_that_lilbee_does_not_read(tmp_path: Path) -> None:
    row = {
        "id": "a/b",
        "gguf": {"architecture": "x", "chat_template": "long"},
        "cardData": {"description": "d", "tags": ["t"]},
    }
    body = hub_store.json.dumps([row]).encode("utf-8")
    hub_store.save(tmp_path, "GET x", _answer(body=body, **{"content-type": "application/json"}))
    read = hub_store.load(tmp_path, "GET x")
    assert read is not None
    assert hub_store.json.loads(read.body) == [
        {"id": "a/b", "gguf": {"architecture": "x"}, "cardData": {"description": "d"}}
    ]
    assert hub_store.trimmed(b"not json", "application/json") == b"not json"
    assert hub_store.trimmed(body, "text/plain") == body


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_rate_limit_or_a_server_error_is_not_recorded(tmp_path: Path, status: int) -> None:
    with pytest.raises(hub_store.Unrecordable, match=f"answered {status}"):
        hub_store.save(tmp_path, "GET x", _answer(status))
    assert hub_store.load(tmp_path, "GET x") is None


def test_the_description_of_a_repository_is_recorded(tmp_path: Path) -> None:
    key = hub_store.request_key("GET", "https://huggingface.co/a/b/resolve/main/README.md")
    hub_store.save(tmp_path, key, _answer(200, b"# Words"))
    answer = hub_store.load(tmp_path, key)
    assert answer is not None
    assert answer.body == b"# Words"


@pytest.mark.parametrize(("url", "size"), [(JUDGED_URL, HEADER_BYTES + 1), (RESOLVE_URL, 1)])
def test_only_the_header_of_a_judged_model_file_is_recorded(
    tmp_path: Path, url: str, size: int
) -> None:
    with pytest.raises(hub_store.Unrecordable, match="is a file download"):
        hub_store.save(tmp_path, f"GET {url}", _answer(206, bytes(size)))
    assert hub_store.load(tmp_path, f"GET {url}") is None
    hub_store.save(tmp_path, f"GET {JUDGED_URL}", _answer(206, bytes(HEADER_BYTES)))
    kept = hub_store.load(tmp_path, f"GET {JUDGED_URL}")
    assert kept == _answer(206, bytes(HEADER_BYTES))


def _part(wanted: str, method: str = "GET") -> hub_store.Answer:
    """The answer to a read of a 100-byte model file whose first 10 bytes are kept."""
    kept = _answer(206, b"0123456789", **{"content-range": "bytes 0-9/100"})
    return hub_store.file_answer(kept, method, wanted)


def test_a_read_inside_the_kept_start_of_a_model_file_gets_those_bytes() -> None:
    answer = _part("bytes=2-5")
    assert answer == hub_store.Answer(206, {"content-range": "bytes 2-5/100"}, b"2345")


@pytest.mark.parametrize(
    ("wanted", "span", "body"),
    [
        ("bytes=8-11", "bytes 8-11/100", b"89\0\0"),
        ("bytes=98-500", "bytes 98-99/100", b"\0\0"),
        ("bytes=95-", "bytes 95-99/100", bytes(5)),
    ],
)
def test_zeros_stand_for_the_weights_after_a_whole_header(
    wanted: str, span: str, body: bytes
) -> None:
    assert _part(wanted) == hub_store.Answer(206, {"content-range": span}, body)


@pytest.mark.parametrize("wanted", ["bytes=100-120", ""])
def test_a_read_that_names_no_bytes_of_a_model_file_fails(wanted: str) -> None:
    assert _part(wanted).status == 404


def test_a_head_request_for_a_model_file_gets_its_size() -> None:
    answer = _part("", method="HEAD")
    assert (answer.status, answer.headers["content-length"], answer.body) == (200, "100", b"")


def test_a_model_file_that_the_hub_refused_stays_refused() -> None:
    assert hub_store.file_answer(_answer(401), "GET", "bytes=0-5").status == 401


@pytest.mark.parametrize("url", [FILE_URL, CONFIG_URL])
@pytest.mark.parametrize("status", [200, 206, 302, 403])
def test_a_file_download_of_any_size_is_not_recorded(tmp_path: Path, url: str, status: int) -> None:
    key = hub_store.request_key("GET", url)
    with pytest.raises(hub_store.Unrecordable, match="is a file download"):
        hub_store.save(tmp_path, key, _answer(status, b"x"))
    assert hub_store.load(tmp_path, key) is None


def test_the_hub_starts_its_proxy_and_gives_the_environment_that_reaches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake_proxy.py"
    fake.write_text(FAKE_PROXY, encoding="utf-8")
    monkeypatch.setattr(hub, "PROXY_COMMAND", (sys.executable, str(fake)))
    monkeypatch.setenv("HF_TOKEN", "from-the-shell")
    with hub.RecordedHub("unit:hub", tmp_path / "work") as recorded:
        env = recorded.env
        recorded.check()
    with hub.RecordedHub("unit:hub", tmp_path / "work") as again:
        second = again.env
    assert env["HTTPS_PROXY"].startswith("http://127.0.0.1:")
    assert env["NO_PROXY"] == "127.0.0.1,localhost"
    assert Path(env["SSL_CERT_FILE"]).read_bytes().endswith(b"THE-AUTHORITY")
    assert env["HF_HUB_DISABLE_XET"] == "1"
    assert [env[name] for name in hub.TOKEN_ENV] == ["", "", ""]
    home = Path(env["HF_HOME"])
    assert home.parent == tmp_path / "work"
    assert not list(home.iterdir())
    assert second["HF_HOME"] != env["HF_HOME"]
    assert env["HF_HUB_CACHE"] == str(home / "hub")
    assert env["HF_TOKEN_PATH"] == str(home / "token")


def test_a_proxy_that_ends_at_start_fails_the_run_with_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = (sys.executable, "-c", "print('no proxy here'); raise SystemExit(1)")
    monkeypatch.setattr(hub, "PROXY_COMMAND", broken)
    with pytest.raises(StepFailure, match="did not start: no proxy here"):
        hub.RecordedHub("unit:hub", tmp_path / "work").__enter__()


def test_a_request_with_no_recorded_answer_fails_the_check_with_its_url(tmp_path: Path) -> None:
    recorded = hub.RecordedHub("unit:hub", tmp_path)
    (tmp_path / "hub-failures.txt").write_text(
        f"no recorded answer: GET {LISTING}\n" * 2, encoding="utf-8"
    )
    with pytest.raises(StepFailure) as failure:
        recorded.check()
    lost = (
        f"the recorded Hub of unit:hub: no recorded answer: GET {LISTING}; to record it, run: "
        "make test-e2e-recorded LILBEE_E2E_HUB_RECORD=1 LILBEE_E2E_SCENARIO=unit:hub"
    )
    assert str(failure.value) == lost
    with pytest.raises(StepFailure) as both:
        recorded.check(StepFailure("step 3 failed"))
    assert str(both.value) == f"step 3 failed; {lost}"


class _Hub:
    """A recorded hub that records how the run used it."""

    env: ClassVar[dict[str, str]] = {"HTTPS_PROXY": "http://proxy"}
    checked: ClassVar[list[Path]] = []

    def __init__(self, scenario_id: str, work: Path, *, broken_model: str) -> None:
        self.work = work

    def __enter__(self) -> _Hub:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def check(self, failure: StepFailure | None = None) -> None:
        self.checked.append(self.work)


@pytest.mark.parametrize(
    ("setup", "env"),
    [(Setup(), _Hub.env), (Setup(hub=HubSource.LIVE), None)],
)
def test_a_scenario_run_uses_the_recorded_hub_unless_it_is_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setup: Setup, env: dict[str, str] | None
) -> None:
    seen: list[Any] = []

    def run(*args: Any, process_extra: dict[str, str] | None = None) -> None:
        seen.append(process_extra)

    monkeypatch.setattr(test_scenarios_run, "RecordedHub", _Hub)
    monkeypatch.setattr(test_scenarios_run, "run_scenario", run)
    monkeypatch.setattr(_Hub, "checked", [])
    scenario = Scenario(id="unit:hub", source=tmp_path, setup=setup)
    test_scenarios_run._run(scenario, Install.source(), tmp_path)
    assert seen == [env]
    assert len(_Hub.checked) == (1 if env else 0)


def test_a_scenario_failure_reaches_the_hub_check_and_stays_the_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = StepFailure("step 3 failed")
    seen: list[StepFailure | None] = []

    class Checking(_Hub):
        def check(self, failure: StepFailure | None = None) -> None:
            seen.append(failure)

    def run(*args: Any, **kwargs: Any) -> None:
        raise broken

    monkeypatch.setattr(test_scenarios_run, "RecordedHub", Checking)
    monkeypatch.setattr(test_scenarios_run, "run_scenario", run)
    scenario = Scenario(id="unit:hub", source=tmp_path, setup=Setup())
    with pytest.raises(StepFailure) as failure:
        test_scenarios_run._run(scenario, Install.source(), tmp_path)
    assert failure.value is broken
    assert seen == [broken]


class _Response:
    def __init__(self, status_code: int, content: bytes, headers: dict[str, str]) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = headers

    @classmethod
    def make(cls, status: int, content: bytes, headers: dict[str, str]) -> _Response:
        return cls(status, content, headers)


def _addon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: bool, broken: str = ""
) -> ModuleType:
    """The proxy addon, loaded beside stand-ins for the modules that the proxy gives it."""
    proxy_package = ModuleType("mitmproxy")
    proxy_package.__dict__["http"] = SimpleNamespace(Response=_Response, HTTPFlow=object)
    monkeypatch.setitem(sys.modules, "mitmproxy", proxy_package)
    monkeypatch.setitem(sys.modules, "hub_store", hub_store)
    monkeypatch.setenv(hub_store.DIR_ENV, str(tmp_path / "answers"))
    monkeypatch.setenv(hub_store.FAILURES_ENV, str(tmp_path / "failures.txt"))
    monkeypatch.setenv(hub_store.RECORD_ENV, "1" if record else "")
    monkeypatch.setenv(hub_store.BROKEN_ENV, broken)
    spec = importlib.util.spec_from_file_location("hub_addon_under_test", hub.ADDON)
    assert spec is not None
    assert spec.loader is not None
    addon = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(addon)
    return addon


def _flow(
    url: str, method: str = "GET", response: _Response | None = None, wanted: str = ""
) -> Any:
    headers = {"range": wanted} if wanted else {}
    request = SimpleNamespace(method=method, pretty_url=url, headers=headers)
    return SimpleNamespace(request=request, response=response, metadata={})


def test_a_replay_refuses_an_unknown_request_with_its_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=False)
    flow = _flow(LISTING)
    addon.request(flow)
    assert flow.response.status_code == 404
    failures = (tmp_path / "failures.txt").read_text(encoding="utf-8")
    assert failures == f"no recorded answer: GET {LISTING}\n"


@pytest.mark.parametrize(("method", "body"), [("GET", b"[1]"), ("HEAD", b"")])
def test_a_recorded_request_is_answered_from_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, body: bytes
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=True)
    hub_store.save(tmp_path / "answers", f"{method} {LISTING}", _answer(body=b"[1]"))
    flow = _flow(LISTING, method)
    addon.request(flow)
    assert (flow.response.status_code, flow.response.content) == (200, body)
    saved = hub_store.answer_path(tmp_path / "answers", f"{method} {LISTING}")
    before = saved.read_bytes()
    flow.response.content = b"changed"
    addon.response(flow)
    assert saved.read_bytes() == before


def test_a_recording_run_sends_an_unknown_request_on_and_saves_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=True)
    flow = _flow(LISTING)
    addon.request(flow)
    assert flow.response is None
    flow.response = _Response(200, b"[2]", {})
    addon.response(flow)
    read = hub_store.load(tmp_path / "answers", f"GET {LISTING}")
    assert read is not None
    assert read.body == b"[2]"


def test_a_replay_saves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    addon = _addon(tmp_path, monkeypatch, record=False)
    addon.response(_flow(LISTING, response=_Response(200, b"[2]", {})))
    assert hub_store.load(tmp_path / "answers", f"GET {LISTING}") is None


class _FromHub(io.BytesIO):
    """What the Hub sends for a part of a model file."""

    status = 206
    headers: ClassVar[dict[str, str]] = {"Content-Range": "bytes 0-65535/70000"}


def test_a_recording_run_keeps_the_header_of_a_judged_model_and_answers_from_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=True)
    asked: list[Any] = []

    def urlopen(request: Any, timeout: float) -> _FromHub:
        asked.append(request)
        return _FromHub(b"GGUF".ljust(HEADER_BYTES + 1, b"x"))

    monkeypatch.setattr(addon.urllib.request, "urlopen", urlopen)
    for wanted, body in [("bytes=0-3", b"GGUF"), ("bytes=4-5", b"xx")]:
        flow = _flow(JUDGED_URL, wanted=wanted)
        addon.request(flow)
        assert (flow.response.status_code, flow.response.content) == (206, body)
    sizes = _flow(JUDGED_URL, "HEAD")
    addon.request(sizes)
    assert sizes.response.headers["content-length"] == "70000"
    assert [r.get_header("Range") for r in asked] == [f"bytes=0-{HEADER_BYTES - 1}"]
    kept = hub_store.load(tmp_path / "answers", f"GET {JUDGED_URL}")
    assert kept is not None
    assert len(kept.body) == HEADER_BYTES


@pytest.mark.parametrize(
    ("code", "status", "failures"),
    [
        (
            401,
            404,
            f"not recorded: GET {JUDGED_URL} is a file download\n"
            f"no recorded answer: GET {JUDGED_URL}\n",
        ),
        (
            429,
            404,
            f"not recorded: the Hub answered 429 to GET {JUDGED_URL}\n"
            f"no recorded answer: GET {JUDGED_URL}\n",
        ),
    ],
)
def test_a_recording_run_keeps_no_refusal_of_a_judged_model_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, status: int, failures: str
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=True)
    (tmp_path / "failures.txt").write_text("", encoding="utf-8")

    def urlopen(request: Any, timeout: float) -> _FromHub:
        raise urllib.error.HTTPError(JUDGED_URL, code, "no", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(addon.urllib.request, "urlopen", urlopen)
    flow = _flow(JUDGED_URL, wanted="bytes=0-3")
    addon.request(flow)
    assert flow.response.status_code == status
    assert (tmp_path / "failures.txt").read_text(encoding="utf-8") == failures


@pytest.mark.parametrize(
    ("url", "wanted"),
    [(JUDGED_URL, "bytes=0-3"), (RESOLVE_URL, ""), (SIZES_URL.format(JUDGED_REPO), "")],
)
def test_a_replay_refuses_a_judged_model_or_a_download_that_was_not_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, wanted: str
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=False)
    flow = _flow(url, wanted=wanted)
    addon.request(flow)
    assert flow.response.status_code == 404
    failures = (tmp_path / "failures.txt").read_text(encoding="utf-8")
    assert failures == f"no recorded answer: GET {url}\n"


@pytest.mark.parametrize("record", [True, False])
@pytest.mark.parametrize(
    ("url", "wanted"), [(RESOLVE_URL, "bytes=0-3"), (SIZES_URL.format("a/b"), "")]
)
def test_the_hub_of_a_run_has_no_other_model_to_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, wanted: str, record: bool
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=record)
    flow = _flow(url, wanted=wanted)
    addon.request(flow)
    assert flow.response.status_code == 404
    addon.response(flow)
    assert not (tmp_path / "failures.txt").exists()
    assert not (tmp_path / "answers").exists()


def test_a_replay_answers_for_the_broken_model_of_a_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=False, broken="a/b")
    flow = _flow(RESOLVE_URL, wanted="bytes=0-255")
    addon.request(flow)
    assert flow.response.status_code == 206
    assert flow.response.content == hub_store.broken_model().body.ljust(256, b"\0")


def test_a_recording_run_reports_an_answer_that_it_cannot_keep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    addon = _addon(tmp_path, monkeypatch, record=True)
    addon.response(_flow(CONFIG_URL, response=_Response(200, b"x", {})))
    failures = (tmp_path / "failures.txt").read_text(encoding="utf-8")
    assert failures == f"not recorded: GET {CONFIG_URL} is a file download\n"


def test_every_recorded_answer_names_its_own_file() -> None:
    files = sorted(hub.HUB_DIR.glob("*.json.gz"))
    assert files
    for path in files:
        key = hub_store.json.loads(hub_store.gzip.decompress(path.read_bytes()))["key"]
        assert hub_store.answer_path(hub.HUB_DIR, key) == path


def test_only_scenarios_that_pull_weights_take_the_live_hub() -> None:
    live = {s.id for s in load_scenarios() if s.setup.hub is HubSource.LIVE}
    assert live == {
        "cli-mac:keep-awake",
        "cli-mac:metal-placement",
        "cli-mac:mlx",
        "cli-models:chat",
        "cli-models:knowledge-base",
        "cli-models:model-browse",
        "cli-models:wiki",
        "cli-models:wiki-pages",
        "cli-models:wiki-write",
        "cli-options:chat-data-dir",
        "cli-options:chat-global",
        "cli-options:chat-model",
        "cli-options:engine-remove",
        "cli-options:models",
        "cli-options:pull-unsupported",
        "failure:cancelled-download",
        "failure:first-run",
        "failure:full-disk",
        "new-user:empty-library-to-answer",
        "tui-catalog-toggle:card-enter",
    }


def test_an_answer_that_was_not_kept_gives_no_record_command(tmp_path: Path) -> None:
    recorded = hub.RecordedHub("unit:hub", tmp_path)
    (tmp_path / "hub-failures.txt").write_text(f"not recorded: GET {LISTING}", encoding="utf-8")
    with pytest.raises(StepFailure) as failure:
        recorded.check()
    assert str(failure.value) == f"the recorded Hub of unit:hub: not recorded: GET {LISTING}"


def test_the_recorded_hub_mark_follows_what_a_scenario_is() -> None:
    by_id = {s.id: s for s in load_scenarios()}

    def marked(scenario_id: str) -> bool:
        param = test_scenarios_run._param(by_id[scenario_id])
        return any(m.name == "recorded_hub" for m in param.marks)

    assert marked("cli-options:validation")
    assert not marked("cli-models:chat")
    cells = [s.id for s in by_id.values() if s.recipe is not None]
    assert cells
    assert not any(marked(cell) for cell in cells)


@pytest.mark.parametrize("recorded", [pytest.param(True, marks=pytest.mark.recorded_hub), False])
def test_only_a_recorded_scenario_sees_the_engines_of_the_checkout(recorded: bool) -> None:
    wheel = importlib.util.find_spec("lilbee_engine_llama_cpp") is not None
    hidden = "engine-free-pythonpath" in os.environ.get("PYTHONPATH", "")
    assert hidden is (wheel and not recorded)


@pytest.mark.parametrize("recorded", [pytest.param(True, marks=pytest.mark.recorded_hub), False])
def test_only_a_recorded_scenario_keeps_the_browser_folder_of_the_run(recorded: bool) -> None:
    kept = os.environ.get("PLAYWRIGHT_BROWSERS_PATH") == BROWSERS_OF_THE_RUN
    assert kept is recorded


@pytest.mark.parametrize(
    ("scenario_id", "isolated"), [("tui-pickers:model-bar-and-picker", True), ("live", False)]
)
def test_only_a_recorded_scenario_runs_on_the_stand_in_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario_id: str, isolated: bool
) -> None:
    scenarios = {s.id: s for s in load_scenarios()}
    scenarios["live"] = Scenario("unit:live", tmp_path, setup=Setup(hub=HubSource.LIVE))
    for name in ("HF_HOME", "LILBEE_MODELS_DIR", "LILBEE_E2E_OUT"):
        monkeypatch.setenv(name, str(tmp_path / name))
    seen: dict[str, Any] = {}

    def capture(scenario: Scenario, install: Install, out: Path) -> None:
        seen["environ"] = dict(os.environ)
        registry = ModelRegistry(canonical_models_dir())
        seen["installed"] = sorted(manifest.hf_repo for manifest in registry.list_installed())

    monkeypatch.setattr(test_scenarios_run, "_run", capture)
    monkeypatch.setattr(test_scenarios_run, "_install", Install.source)
    # Under the scratch home, so the live branch changes the variables back to the real ones.
    scratch_home = os.environ["HOME"]
    real_home = str(tmp_path / "real-home")
    monkeypatch.setitem(conftest.REAL_HOME_ENVIRONMENT, "HOME", real_home)
    monkeypatch.setitem(conftest.REAL_HOME_ENVIRONMENT, "XDG_DATA_HOME", real_home)

    test_scenarios_run.test_scenario(scenarios[scenario_id], tmp_path, monkeypatch)

    environ = seen["environ"]
    assert environ["LILBEE_E2E_OUT"] == str(tmp_path / "LILBEE_E2E_OUT")
    assert environ["HOME"] == (scratch_home if isolated else real_home)
    assert ("HF_HOME" in environ) is not isolated
    assert ("LILBEE_MODELS_DIR" in environ) is not isolated
    stand_ins = ["Qwen/Qwen3-0.6B-GGUF", "Qwen/Qwen3-4B-GGUF", "Qwen/Qwen3-Embedding-0.6B-GGUF"]
    assert seen["installed"] == (stand_ins if isolated else [])
