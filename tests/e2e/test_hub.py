"""The recorded Hub: what it keeps, what it refuses, and how a scenario run uses it."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

from tests.e2e import hub, hub_store, test_scenarios_run
from tests.e2e.driver import Install
from tests.e2e.scenarios import HubSource, Scenario, Setup, load_scenarios
from tests.e2e.terminal import StepFailure

LISTING = "https://huggingface.co/api/models?search=GGUF&limit=2"
SIGNED = "https://cas.gcp.cdn.hf.co/blob/ab?X-Amz-Signature=one&xip=abc"

# A stand-in for mitmdump: it writes the certificate and takes the port.
FAKE_PROXY = """
import socket, sys
args = sys.argv[1:]
port = int(args[args.index("--listen-port") + 1])
confdir = next(a for a in args if a.startswith("confdir=")).split("=", 1)[1]
import pathlib
pathlib.Path(confdir).mkdir(parents=True)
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


def test_a_range_request_is_not_the_request_for_the_whole_file() -> None:
    whole = hub_store.request_key("GET", LISTING)
    assert hub_store.request_key("GET", LISTING, "bytes=0-9") != whole
    assert hub_store.request_key("HEAD", LISTING) != whole


def test_the_signature_of_a_file_host_is_neither_kept_nor_part_of_the_key(tmp_path: Path) -> None:
    again = SIGNED.replace("Signature=one", "Signature=two")
    assert hub_store.request_key("GET", SIGNED) == hub_store.request_key("GET", again)
    assert hub_store.stable_url(LISTING) == LISTING
    hub_store.save(tmp_path, "GET x", _answer(302, b"", location=SIGNED))
    read = hub_store.load(tmp_path, "GET x")
    assert read is not None
    assert read.headers["location"] == "https://cas.gcp.cdn.hf.co/blob/ab"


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


def test_a_listing_is_measured_without_the_unread_fields(tmp_path: Path) -> None:
    row = {"id": "a/b", "chat_template": "x" * (hub_store.MAX_BODY + 1)}
    body = hub_store.json.dumps([row]).encode("utf-8")
    hub_store.save(tmp_path, "GET x", _answer(body=body, **{"content-type": "application/json"}))
    assert hub_store.load(tmp_path, "GET x") is not None


@pytest.mark.parametrize("status", [429, 500, 503])
def test_a_rate_limit_or_a_server_error_is_not_recorded(tmp_path: Path, status: int) -> None:
    with pytest.raises(hub_store.Unrecordable, match=f"answered {status}"):
        hub_store.save(tmp_path, "GET x", _answer(status))
    assert hub_store.load(tmp_path, "GET x") is None


def test_a_model_download_is_not_recorded(tmp_path: Path) -> None:
    with pytest.raises(hub_store.Unrecordable, match="is a download"):
        hub_store.save(tmp_path, "GET x", _answer(body=b"0" * (hub_store.MAX_BODY + 1)))
    assert hub_store.load(tmp_path, "GET x") is None


def test_the_hub_starts_its_proxy_and_gives_the_environment_that_reaches_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "fake_proxy.py"
    fake.write_text(FAKE_PROXY, encoding="utf-8")
    monkeypatch.setattr(hub, "PROXY_COMMAND", (sys.executable, str(fake)))
    with hub.RecordedHub(tmp_path / "work") as recorded:
        env = recorded.env
        recorded.check()
    assert env["HTTPS_PROXY"].startswith("http://127.0.0.1:")
    assert env["NO_PROXY"] == "127.0.0.1,localhost"
    assert Path(env["SSL_CERT_FILE"]).read_bytes().endswith(b"THE-AUTHORITY")
    assert env["HF_HUB_DISABLE_XET"] == "1"


def test_a_proxy_that_ends_at_start_fails_the_run_with_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = (sys.executable, "-c", "print('no proxy here'); raise SystemExit(1)")
    monkeypatch.setattr(hub, "PROXY_COMMAND", broken)
    with pytest.raises(StepFailure, match="did not start: no proxy here"):
        hub.RecordedHub(tmp_path / "work").__enter__()


def test_a_request_with_no_recorded_answer_fails_the_check_with_its_url(tmp_path: Path) -> None:
    recorded = hub.RecordedHub(tmp_path)
    (tmp_path / "hub-failures.txt").write_text(f"no recorded answer: GET {LISTING}\n" * 2)
    with pytest.raises(StepFailure) as failure:
        recorded.check()
    assert str(failure.value) == f"the recorded Hub: no recorded answer: GET {LISTING}"


class _Hub:
    """A recorded hub that records how the run used it."""

    env: ClassVar[dict[str, str]] = {"HTTPS_PROXY": "http://proxy"}
    checked: ClassVar[list[Path]] = []

    def __init__(self, work: Path) -> None:
        self.work = work

    def __enter__(self) -> _Hub:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def check(self) -> None:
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


def test_every_recorded_answer_names_its_own_file() -> None:
    files = sorted(hub.HUB_DIR.glob("*.json.gz"))
    assert files
    for path in files:
        key = hub_store.json.loads(hub_store.gzip.decompress(path.read_bytes()))["key"]
        assert hub_store.answer_path(hub.HUB_DIR, key) == path


def test_only_scenarios_that_pull_weights_take_the_live_hub() -> None:
    live = {s.id for s in load_scenarios() if s.setup.hub is HubSource.LIVE}
    assert live
    # Its Enter queues a real download.
    terminal = {name for name in live if name.startswith("tui-")}
    assert terminal == {"tui-catalog-toggle:card-enter"}
