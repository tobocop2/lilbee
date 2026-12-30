"""Two engine launches that share a card never overrun it: the config's own command is run.

The fake engine reads the free memory of a fake card (its fit), waits, then allocates what the
fit chose (its allocation); an allocation past the card exits with an out-of-memory error. The
test builds the llama-swap config with the product code and runs each model's command with its
env, as llama-swap does on the first request, so the wrapped command is what is under test.
The oracle is the card: it holds CAPACITY MiB, and every launch that can start must answer
health.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

import lilbee
from lilbee.providers.fleet import card_scope
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.swap_config import build_swap_config
from lilbee.providers.roles import WorkerRole
from tests._engine_key import key_for
from tests._reserved_port import reserved_port
from tests.conftest import child_pythonpath

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the fake card uses flock")

CAPACITY = 14704  # MiB free on the T4 of the measured race
MARGIN = 1024  # the engine's own fit margin
FIT_TO_ALLOC_S = 0.4  # the window between the fit read and the allocation
LOAD_S = 0.3  # allocation to healthy
PEER_WAIT_S = 20.0  # bounds a hang when the other card's load never starts
START_BUDGET_S = 60.0
CHAT = (8111, 2500)  # (need MiB, floor MiB the fit may shrink to)
EMBED_648 = (8034, 2000)
EMBED_8192 = (10612, 2000)
RERANK = (9000, 2000)
SMALL_EMBED = (1500, 1000)
SMALL_RERANK = (1200, 600)

_ENGINE_SRC = r"""
import argparse, fcntl, json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--card", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--need", type=int, required=True)
ap.add_argument("--floor", type=int, required=True)
ap.add_argument("--margin", type=int, required=True)
ap.add_argument("--fit-delay", type=float, required=True)
ap.add_argument("--load-delay", type=float, required=True)
ap.add_argument("--crash", action="store_true")
ap.add_argument("--peer")  # a card file that another load must read before this one allocates
ap.add_argument("--peer-wait", type=float)
a = ap.parse_args()


def txn(fn, card=None):
    card = card or a.card
    with open(card + ".lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        state = json.load(open(card))
        out = fn(state)
        json.dump(state, open(card, "w"))
        return out


def event(state, what):
    state["events"].append({"name": a.name, "what": what, "t": time.time()})


txn(lambda s: event(s, "start"))
if a.crash:
    print("fake engine: model file is corrupt", flush=True)
    sys.exit(2)


def read_free(s):
    event(s, "fit")
    return s["capacity"] - sum(s["held"].values())


free = txn(read_free)


def peer_has_read():
    return txn(
        lambda s: any(e["what"] == "fit" and e["name"] != a.name for e in s["events"]), a.peer
    )


if a.peer:
    give_up = time.monotonic() + a.peer_wait
    while not peer_has_read():
        if time.monotonic() > give_up:
            print("fake engine: the other load never read its card", flush=True)
            sys.exit(4)
        time.sleep(0.02)
take = min(a.need, free - a.margin)
if take < a.floor:
    print("fit: does not fit even at the floor", flush=True)
    sys.exit(3)
time.sleep(a.fit_delay)


def alloc(s):
    if sum(s["held"].values()) + take > s["capacity"]:
        event(s, "oom")
        return False
    s["held"][a.name] = take
    event(s, "alloc")
    return True


if not txn(alloc):
    print("cudaMalloc failed: out of memory", flush=True)
    sys.exit(1)
time.sleep(a.load_delay)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_):
        pass


class SharedPortServer(HTTPServer):
    allow_reuse_port = True

server = SharedPortServer(("127.0.0.1", a.port), Handler)
txn(lambda s: event(s, "ready"))


def stop(*_):
    txn(lambda s: s["held"].pop(a.name, None))
    os._exit(0)


signal.signal(signal.SIGTERM, stop)
server.serve_forever()
"""


@dataclass
class _Load:
    name: str
    healthy: bool
    detail: str


@dataclass
class _Spec:
    role: WorkerRole
    sizes: tuple[int, int]
    devices: str | None
    crash: bool = False
    card: str | None = None  # the fake card this launch allocates on, when it pins none
    peer: str | None = None  # behind the gate, the card whose load must read before this allocates


@pytest.fixture(autouse=True)
def _linux(monkeypatch: pytest.MonkeyPatch) -> None:
    """A launch that pins no card sees every card on Linux; Metal is the one exception."""
    monkeypatch.setattr(card_scope, "sys", SimpleNamespace(platform="linux"))


@pytest.fixture
def procs() -> Iterator[list[subprocess.Popen[str]]]:
    started: list[subprocess.Popen[str]] = []
    yield started
    for proc in started:
        proc.terminate()
    for proc in started:
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _launch(spec: _Spec, card: Path, engine: Path, peer: Path | None) -> InstanceLaunch:
    argv = [
        sys.executable,
        str(engine),
        "--card",
        str(card),
        "--name",
        spec.role.value,
        "--need",
        str(spec.sizes[0]),
        "--floor",
        str(spec.sizes[1]),
        "--margin",
        str(MARGIN),
        "--fit-delay",
        str(FIT_TO_ALLOC_S),
        "--load-delay",
        str(LOAD_S),
    ]
    if spec.crash:
        argv.append("--crash")
    if peer is not None:
        argv += ["--peer", str(peer), "--peer-wait", str(PEER_WAIT_S)]
    env = {} if spec.devices is None else {"CUDA_VISIBLE_DEVICES": spec.devices}
    return InstanceLaunch(
        role=spec.role,
        argv=argv,
        env_overrides=env,
        model=f"{spec.role.value}.gguf",
        weights_bytes=1 << 30,
    )


def _first_request(
    launch: InstanceLaunch, port: int, lock_dir: Path | None, procs: list[subprocess.Popen[str]]
) -> _Load:
    """What llama-swap does on the first request: run cmd with env, wait for the health answer."""
    text = build_swap_config(
        [launch],
        {launch.model_id: port},
        engine_logs={},
        key=key_for([launch]),
        lock_dir=lock_dir,
    )
    entry = json.loads(text)["models"][launch.model_id]
    env = dict(os.environ)
    env["PYTHONPATH"] = child_pythonpath(Path(lilbee.__file__).resolve().parent.parent)
    for pair in entry.get("env", []):
        key, _, value = pair.partition("=")
        env[key] = value
    proc = subprocess.Popen(
        shlex.split(entry["cmd"]),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        start_new_session=True,
    )
    assert os.getpgid(proc.pid) != os.getpgrp()
    procs.append(proc)
    name = launch.role.value
    deadline = time.monotonic() + START_BUDGET_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = (proc.stdout.read() if proc.stdout else "").strip().splitlines()
            return _Load(name, False, f"rc={proc.returncode} {tail[-1] if tail else ''}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as reply:
                if reply.status == 200:
                    return _Load(name, True, "healthy")
        except OSError:
            pass
        time.sleep(0.05)
    return _Load(name, False, "no health before the budget")


def _start_together(
    specs: list[_Spec], tmp_path: Path, procs: list[subprocess.Popen[str]], *, gated: bool = True
) -> list[_Load]:
    """Start every launch at one instant, each in its own swap process, on the fake cards."""
    engine = tmp_path / "engine.py"
    engine.write_text(_ENGINE_SRC, encoding="utf-8")
    lock_dir = tmp_path / "locks" if gated else None
    cards: dict[str, Path] = {}
    jobs: list[tuple[InstanceLaunch, int]] = []
    with ExitStack() as ports:
        for spec in specs:
            key = spec.card or (spec.devices if spec.devices is not None else "none")
            if key not in cards:
                cards[key] = tmp_path / f"card-{key}.json"
                cards[key].write_text(
                    json.dumps({"capacity": CAPACITY, "held": {}, "events": []}), encoding="utf-8"
                )
            port = ports.enter_context(reserved_port())
            # With no gate every load reads before any allocates, however late it starts.
            peer_key = spec.peer if gated else key
            peer = None if peer_key is None else tmp_path / f"card-{peer_key}.json"
            jobs.append((_launch(spec, cards[key], engine, peer), port))
        loads: list[_Load | None] = [None] * len(jobs)
        barrier = threading.Barrier(len(jobs))

        def go(index: int) -> None:
            barrier.wait()
            launch, port = jobs[index]
            loads[index] = _first_request(launch, port, lock_dir, procs)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    return [load for load in loads if load is not None]


def _events(tmp_path: Path, card: str) -> list[dict]:
    return json.loads((tmp_path / f"card-{card}.json").read_text(encoding="utf-8"))["events"]


def _failures(loads: list[_Load], *, allowed: frozenset[str] = frozenset()) -> list[str]:
    return [
        f"{load.name}: {load.detail}"
        for load in loads
        if not load.healthy and load.name not in allowed
    ]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_Spec(WorkerRole.CHAT, CHAT, "0"), _Spec(WorkerRole.EMBED, EMBED_648, "0")),
        (_Spec(WorkerRole.CHAT, CHAT, "0"), _Spec(WorkerRole.EMBED, EMBED_8192, "0")),
        (_Spec(WorkerRole.CHAT, CHAT, "0"), _Spec(WorkerRole.RERANK, RERANK, "0")),
        (_Spec(WorkerRole.EMBED, SMALL_EMBED, "0"), _Spec(WorkerRole.RERANK, SMALL_RERANK, "0")),
    ],
    ids=["chat+embed", "chat+embed-big-batch", "chat+rerank", "embed+rerank-small"],
)
def test_two_launches_on_one_card_both_answer_health(
    first: _Spec, second: _Spec, tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    assert _failures(_start_together([first, second], tmp_path, procs)) == []


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_Spec(WorkerRole.CHAT, CHAT, "0"), _Spec(WorkerRole.EMBED, EMBED_648, "0")),
        (_Spec(WorkerRole.CHAT, CHAT, "0"), _Spec(WorkerRole.RERANK, RERANK, "0")),
    ],
    ids=["chat+embed", "chat+rerank"],
)
def test_without_the_gate_one_of_the_two_launches_runs_out_of_memory(
    first: _Spec, second: _Spec, tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    loads = _start_together([first, second], tmp_path, procs, gated=False)
    assert [load for load in loads if "out of memory" in load.detail]


def test_one_launch_alone_answers_health(
    tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    loads = _start_together([_Spec(WorkerRole.CHAT, CHAT, "0")], tmp_path, procs)
    assert _failures(loads) == []


def test_a_launch_that_exits_at_start_leaves_the_card_to_the_next_launch(
    tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    loads = _start_together(
        [
            _Spec(WorkerRole.EMBED, EMBED_648, "0", crash=True),
            _Spec(WorkerRole.CHAT, CHAT, "0"),
        ],
        tmp_path,
        procs,
    )
    assert _failures(loads, allowed=frozenset({"embed"})) == []
    assert [load.detail for load in loads if load.name == "embed"] == [
        "rc=2 fake engine: model file is corrupt"
    ]


def test_launches_on_two_cards_load_at_the_same_time(
    tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    # Neither engine turns healthy before the other has read its card, so a gate that
    # starts the two loads one after the other fails the first one.
    loads = _start_together(
        [
            _Spec(WorkerRole.CHAT, CHAT, "0", peer="1"),
            _Spec(WorkerRole.EMBED, EMBED_648, "1", peer="0"),
        ],
        tmp_path,
        procs,
    )
    assert _failures(loads) == []


def test_two_launches_that_pin_no_card_both_answer_health(
    tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    loads = _start_together(
        [_Spec(WorkerRole.CHAT, CHAT, None), _Spec(WorkerRole.EMBED, EMBED_648, None)],
        tmp_path,
        procs,
    )
    assert _failures(loads) == []


@pytest.mark.parametrize("trial", range(3))
def test_a_launch_that_pins_no_card_and_a_pinned_launch_serialize_on_a_card_with_no_lock_file(
    trial: int, tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    assert not (tmp_path / "locks").exists()
    loads = _start_together(
        [
            _Spec(WorkerRole.CHAT, CHAT, None, card="0"),
            _Spec(WorkerRole.EMBED, EMBED_648, "0", card="0"),
        ],
        tmp_path,
        procs,
    )
    assert _failures(loads) == []
    events = _events(tmp_path, "0")
    alloc_at = {e["name"]: e["t"] for e in events if e["what"] == "alloc"}
    fit_at = {e["name"]: e["t"] for e in events if e["what"] == "fit"}
    first, second = sorted(alloc_at, key=alloc_at.__getitem__)
    assert fit_at[second] > alloc_at[first]


def test_without_the_gate_an_unpinned_and_a_pinned_launch_on_one_card_run_out_of_memory(
    tmp_path: Path, procs: list[subprocess.Popen[str]]
) -> None:
    loads = _start_together(
        [
            _Spec(WorkerRole.CHAT, CHAT, None, card="0"),
            _Spec(WorkerRole.EMBED, EMBED_648, "0", card="0"),
        ],
        tmp_path,
        procs,
        gated=False,
    )
    assert [load for load in loads if "out of memory" in load.detail]
