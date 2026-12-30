"""The recorded Hugging Face Hub of the scenarios: a mitmproxy that answers from a folder.

Only the Hub's hosts are intercepted; every other host is passed through. A request with no
recorded answer is refused and fails the scenario with its URL.

Each scenario has its own empty Hugging Face folder and no token, so a request that a cached
file would hide reaches the proxy. A file download is never recorded: a scenario that downloads
takes the live Hub.

lilbee reads the file sizes and the header of a model to judge it, and which models it reads depends
on the memory and the speed of the machine. So only the models in ``JUDGED_MODELS`` have those
answers. To the same question about any other model the answer is 404, and the catalog shows it as
not checked on every machine. The ``broken_model`` of a scenario names a repository whose files the
engine refuses.

A run with ``LILBEE_E2E_HUB_RECORD=1`` records each request that the folder lacks:
``make test-e2e-recorded LILBEE_E2E_HUB_RECORD=1``. To record every answer again, delete
``tests/e2e/fixtures/hub`` first, then change the model names that the scenarios expect to the
ones that the new answers list.
"""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from types import TracebackType

import certifi

from tests.e2e.hub_store import (
    BROKEN_ENV,
    DIR_ENV,
    FAILURES_ENV,
    HUB_HOSTS,
    NO_ANSWER,
    RECORD_ENV,
    SCENARIO_ENV,
)
from tests.e2e.scenarios import FIXTURE_DIR, HERE
from tests.e2e.terminal import POLL_PAUSE, StepFailure

HUB_DIR = FIXTURE_DIR.parent / "hub"
ADDON = HERE / "hub_addon.py"
# `uv tool run` keeps the proxy and its dependencies out of the project's lock.
PROXY_COMMAND = ("uv", "tool", "run", "--from", "mitmproxy==12.3.2", "mitmdump")
START_TIMEOUT = 300.0
STOP_TIMEOUT = 30.0
RECORD_TARGET = "test-e2e-recorded"
LOOPBACK = "127.0.0.1"
# Each of these can carry a Hugging Face token into a run; an empty value is no token.
TOKEN_ENV = ("LILBEE_HF_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
CA_NAME = "mitmproxy-ca-cert.pem"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        return probe.getsockname()[1]


class RecordedHub:
    """A proxy for the run of one scenario; `env` sends lilbee's Hub requests to it."""

    def __init__(
        self, scenario_id: str, work: Path, folder: Path = HUB_DIR, *, broken_model: str = ""
    ) -> None:
        self._scenario_id = scenario_id
        self._work = work
        self._folder = folder
        self._broken_model = broken_model
        self._failures = work / "hub-failures.txt"
        self._process: subprocess.Popen[bytes] | None = None
        self.env: dict[str, str] = {}

    def __enter__(self) -> RecordedHub:
        self._work.mkdir(parents=True, exist_ok=True)
        self._failures.write_text("", encoding="utf-8")
        port = _free_port()
        confdir = self._work / "proxy"
        command = [
            *PROXY_COMMAND,
            "--listen-host",
            LOOPBACK,
            "--listen-port",
            str(port),
            "--set",
            f"confdir={confdir}",
            "--set",
            "connection_strategy=lazy",
            "--allow-hosts",
            HUB_HOSTS,
            "--scripts",
            str(ADDON),
        ]
        env = {
            **os.environ,
            DIR_ENV: str(self._folder),
            FAILURES_ENV: str(self._failures),
            BROKEN_ENV: self._broken_model,
        }
        log = self._work / "hub-proxy.log"
        with log.open("wb") as sink:
            self._process = subprocess.Popen(command, env=env, stdout=sink, stderr=sink)
        self._wait_for(port, log)
        bundle = self._work / "ca-bundle.pem"
        authority = (confdir / CA_NAME).read_bytes()
        bundle.write_bytes(Path(certifi.where()).read_bytes() + authority)
        proxy = f"http://{LOOPBACK}:{port}"
        local = f"{LOOPBACK},localhost"
        home = Path(tempfile.mkdtemp(prefix="hf-home-", dir=self._work))
        self.env = {
            **dict.fromkeys(TOKEN_ENV, ""),
            "HF_HOME": str(home),
            "HF_HUB_CACHE": str(home / "hub"),
            "HF_TOKEN_PATH": str(home / "token"),
            "HTTPS_PROXY": proxy,
            "https_proxy": proxy,
            "NO_PROXY": local,
            "no_proxy": local,
            "SSL_CERT_FILE": str(bundle),
            # The other transfer protocol of the Hub client does not go through the proxy.
            "HF_HUB_DISABLE_XET": "1",
        }
        return self

    def _wait_for(self, port: int, log: Path) -> None:
        assert self._process is not None
        deadline = time.monotonic() + START_TIMEOUT
        while self._process.poll() is None and time.monotonic() < deadline:
            try:
                socket.create_connection((LOOPBACK, port), timeout=1).close()
                return
            except OSError:
                time.sleep(POLL_PAUSE)
        self._stop()
        output = log.read_text(encoding="utf-8", errors="replace")[-500:]
        raise StepFailure(f"the Hub proxy did not start: {output}")

    def _stop(self) -> None:
        if self._process is None:
            return
        self._process.terminate()
        try:
            self._process.wait(timeout=STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._stop()

    def check(self, failure: StepFailure | None = None) -> None:
        """Fail when a request had no recorded answer, or an answer was not recorded.

        The message starts with `failure`, the failure of the scenario, when there is one. A
        missing answer adds the command that records it.
        """
        lines = sorted(set(self._failures.read_text(encoding="utf-8").splitlines()))
        if not lines:
            return
        message = f"the recorded Hub of {self._scenario_id}: " + "; ".join(lines)
        if any(line.startswith(NO_ANSWER) for line in lines):
            message += (
                f"; to record it, run: make {RECORD_TARGET} {RECORD_ENV}=1 "
                f"{SCENARIO_ENV}={self._scenario_id}"
            )
        if failure is not None:
            message = f"{failure}; {message}"
        raise StepFailure(message) from failure
