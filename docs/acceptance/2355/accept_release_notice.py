"""Acceptance rows for #2355: lilbee tells the user when a newer release exists.

Run on a build host with no network beyond 127.0.0.1:

    PYTHONPATH=<checkout>/src:<checkout> <venv>/bin/python -B accept_release_notice.py [--selftest]

The rule is in rulings/2355.md. Every product symbol the rows need is named once, in ``Product``.
A missing symbol makes each row that needs it print RED with ``contract symbol absent``.
``oracle_*`` functions are a short statement of the rule written here, not a copy of product code.
Rows print GREEN, RED or OPEN. OPEN marks a cell the issue leaves unanswered: the owner decides.

Groups:
  G1  newer, equal, older, pre-release, draft and malformed tags against a current version.
  G2  install channel: every channel, its evidence, its upgrade command, and the precedence.
  G3  fetch: failures, cache freshness, once per process, offline, and what the request sends.
  G4  setting: off means no request and no line, for every channel; entry-point parity.
  G5  surfaces: CLI line on a terminal, never with --json, never in mcp or serve; TUI toast.
"""

from __future__ import annotations

import argparse
import asyncio
import http.server
import importlib
import itertools
import json
import os
import pty
import select
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

CURRENT = "0.6.90b693"
NEWEST_TAG = "v0.6.99b1"
NEWEST = "0.6.99b1"
DAY_S = 24 * 3600
ALLOWED_HEADERS = {"host", "user-agent", "accept", "accept-encoding", "connection"}
GITHUB_DEFAULT = "https://api.github.com/repos/tobocop2/lilbee/releases/latest"


@dataclass
class Row:
    group: str
    name: str
    status: str
    why: str = ""


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)

    def add(self, group: str, name: str, ok: bool, why: str = "") -> None:
        self.rows.append(Row(group, name, "GREEN" if ok else "RED  ", why))

    def open(self, group: str, name: str, why: str) -> None:
        self.rows.append(Row(group, name, "OPEN ", why))

    def show(self) -> int:
        for r in self.rows:
            print(f"{r.status} {r.group} {r.name} {r.why}".rstrip())
        count = {k: sum(r.status.strip() == k for r in self.rows) for k in ("GREEN", "RED", "OPEN")}
        print(f"SUMMARY rows={len(self.rows)} green={count['GREEN']} red={count['RED']} open={count['OPEN']}")
        return 0


class Absent(Exception):
    """A contract symbol the rows need does not exist."""


@dataclass(frozen=True)
class Facts:
    """The run-time facts one detection reads; the product builds the same shape from the host."""

    frozen: bool = False
    installer: str | None = None
    editable: bool = False
    prefix: str = "/home/u/.venv"
    exe: str = "/usr/bin/python3"
    env: tuple[tuple[str, str], ...] = ()
    existing: frozenset[str] = frozenset()
    pacman_package: str | None = None


class Product:
    """Every product symbol the rows use. A fix lane may rename one here and say so."""

    MODULE = "lilbee.app.release_check"

    @classmethod
    def _mod(cls) -> Any:
        try:
            return importlib.import_module(cls.MODULE)
        except ImportError as error:
            raise Absent(f"contract symbol absent: {cls.MODULE} ({error})") from error

    @classmethod
    def _sym(cls, name: str) -> Any:
        mod = cls._mod()
        if not hasattr(mod, name):
            raise Absent(f"contract symbol absent: {cls.MODULE}.{name}")
        return getattr(mod, name)

    @classmethod
    def detect_channel(cls, facts: Facts) -> str:
        """The channel value (a StrEnum member's value) for a facts snapshot."""
        return str(cls._sym("detect_channel")(facts).value)

    @classmethod
    def upgrade_command(cls, channel: str, pacman_package: str | None) -> str | None:
        return cls._sym("upgrade_command")(channel, pacman_package)

    @classmethod
    def newer_release(cls, current: str, tag: str, prerelease: bool, draft: bool) -> str | None:
        return cls._sym("newer_release")(current, tag, prerelease, draft)

    @classmethod
    def release_line(cls, url: str, cache: Path, facts: Facts, current: str, now: float) -> str | None:
        """The line to show, or None; one call is one process's one check."""
        return cls._sym("release_line")(url, cache, facts, current, now)

    @classmethod
    def reset(cls) -> None:
        """Forget the once-per-process state."""
        cls._sym("reset_release_check")()


def oracle_newer(current: str, tag: str, prerelease: bool, draft: bool) -> str | None:
    if prerelease or draft:
        return None
    try:
        latest = Version(tag[1:] if tag[:1] == "v" else tag)
        mine = Version(current)
    except (InvalidVersion, TypeError):
        return None
    return str(latest) if latest > mine else None


def oracle_channel(f: Facts) -> tuple[str, str | None]:
    """The channel and its command. Order: npm sentinel, then frozen builds, then pip family."""
    env = dict(f.env)
    if env.get("LILBEE_LAUNCHER_ACTIVE") == "1":
        return "npm", "npm install -g lilbee@latest"
    if f.frozen:
        if f.existing & {"/.dockerenv", "/run/.containerenv"}:
            return "docker", "docker pull ghcr.io/tobocop2/lilbee:latest"
        if f.pacman_package:
            return "aur", f"yay -Syu {f.pacman_package}"
        if "/Cellar/lilbee" in f.exe:
            return "homebrew", "brew upgrade lilbee"
        if "\\scoop\\apps\\lilbee" in f.exe:
            return "scoop", "scoop update lilbee"
        return "executable", "https://github.com/tobocop2/lilbee/releases/latest"
    if f.editable or f.installer not in ("pip", "uv"):
        return "unknown", None
    if "/pipx/venvs/" in f.prefix:
        return "pipx", "pipx upgrade lilbee"
    if "/uv/tools/" in f.prefix:
        return "uv_tool", "uv tool upgrade lilbee"
    return "pip", "pip install --upgrade lilbee"


def channel_cases() -> list[tuple[str, Facts]]:
    docker = frozenset({"/.dockerenv"})
    npm = (("LILBEE_LAUNCHER_ACTIVE", "1"),)
    return [
        ("pip", Facts(installer="pip")),
        ("uv pip", Facts(installer="uv")),
        ("pipx", Facts(installer="pip", prefix="/home/u/.local/pipx/venvs/lilbee")),
        ("uv tool", Facts(installer="uv", prefix="/home/u/.local/share/uv/tools/lilbee")),
        ("editable checkout", Facts(installer="pip", editable=True)),
        ("conda or unknown installer", Facts(installer=None)),
        ("npm shim", Facts(frozen=True, exe="/home/u/.cache/lilbee/bin/lilbee", env=npm)),
        ("aur lilbee", Facts(frozen=True, exe="/usr/bin/lilbee", pacman_package="lilbee")),
        ("aur lilbee-cuda", Facts(frozen=True, exe="/usr/bin/lilbee", pacman_package="lilbee-cuda")),
        ("docker", Facts(frozen=True, exe="/usr/local/bin/lilbee", existing=docker)),
        ("podman", Facts(frozen=True, exe="/usr/local/bin/lilbee", existing=frozenset({"/run/.containerenv"}))),
        ("homebrew", Facts(frozen=True, exe="/opt/homebrew/Cellar/lilbee/0.6.90b693/bin/lilbee")),
        ("scoop", Facts(frozen=True, exe="C:\\Users\\u\\scoop\\apps\\lilbee\\current\\lilbee.exe")),
        ("standalone executable", Facts(frozen=True, exe="/home/u/bin/lilbee")),
        ("copied to /usr/bin, not owned by pacman", Facts(frozen=True, exe="/usr/bin/lilbee")),
        ("npm shim over a homebrew path", Facts(frozen=True, exe="/opt/homebrew/Cellar/lilbee/1/bin/lilbee", env=npm)),
        ("docker image run through the npm shim", Facts(frozen=True, exe="/usr/local/bin/lilbee", existing=docker, env=npm)),
        ("sentinel value 0 is not npm", Facts(frozen=True, exe="/home/u/bin/lilbee", env=(("LILBEE_LAUNCHER_ACTIVE", "0"),))),
        ("pip install with the npm sentinel set", Facts(installer="pip", env=npm)),
    ]


class Fake:
    """A local release server. Modes name one reply; every request is kept for the privacy row."""

    def __init__(self) -> None:
        self.mode = "newer"
        self.requests: list[tuple[str, dict[str, str]]] = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                outer.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
                outer.reply(self)

        self.server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.server.allow_reuse_address = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/repos/tobocop2/lilbee/releases/latest"

    def reply(self, h: http.server.BaseHTTPRequestHandler) -> None:
        mode = self.mode
        if mode in ("403", "404", "429", "500"):
            h.send_response(int(mode))
            h.send_header("Content-Length", "0")
            h.end_headers()
            return
        bodies = {
            "newer": json.dumps({"tag_name": NEWEST_TAG, "prerelease": False, "draft": False}),
            "equal": json.dumps({"tag_name": "v" + CURRENT, "prerelease": False, "draft": False}),
            "older": json.dumps({"tag_name": "v0.6.1", "prerelease": False, "draft": False}),
            "prerelease": json.dumps({"tag_name": NEWEST_TAG, "prerelease": True, "draft": False}),
            "bad_json": "{not json",
            "array": json.dumps([{"tag_name": NEWEST_TAG}]),
            "no_tag": json.dumps({"prerelease": False}),
            "tag_not_text": json.dumps({"tag_name": 7, "prerelease": False}),
            "tag_garbage": json.dumps({"tag_name": "latest", "prerelease": False}),
            "empty": "",
        }
        if mode == "cut":
            h.send_response(200)
            h.send_header("Content-Length", "500")
            h.end_headers()
            h.wfile.write(b'{"tag_name": "v0.6.9')
            h.wfile.flush()
            h.close_connection = True
            return
        body = bodies[mode].encode()
        h.send_response(200)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def closed_port_url() -> str:
    with socketserver.TCPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler) as s:
        port = s.server_address[1]
    return f"http://127.0.0.1:{port}/repos/tobocop2/lilbee/releases/latest"


def attempt(report: Report, group: str, name: str, check: Callable[[], tuple[bool, str]]) -> None:
    try:
        ok, why = check()
    except Absent as error:
        report.add(group, name, False, str(error))
        return
    except Exception as error:  # noqa: BLE001 - a product crash is a red row, not a harness crash
        report.add(group, name, False, f"raised {type(error).__name__}: {error}")
        return
    report.add(group, name, ok, why)


def g1(report: Report) -> None:
    currents = [CURRENT, "0.6.90b694", "0.6.90", "0.7.0", "0.6.89", "0.6.90rc1", "0.6.90.dev1", "0.6.90+local", "0.0.0", "junk", ""]
    tags = [NEWEST_TAG, "v0.6.90b694", "v" + CURRENT, "v0.6.1", "0.6.99b1", "v0.6.90", "v0.6.91", "latest", "", "v", "v1.x", "vv1", "0.6.99-beta.1"]
    for current, tag, pre, draft in itertools.product(currents, tags, (False, True), (False, True)):
        name = f"cur={current!r} tag={tag!r} pre={pre} draft={draft}"

        def check(c: str = current, t: str = tag, p: bool = pre, d: bool = draft) -> tuple[bool, str]:
            got, want = Product.newer_release(c, t, p, d), oracle_newer(c, t, p, d)
            return got == want, f"got={got!r} want={want!r}"

        attempt(report, "G1", name, check)


def g2(report: Report) -> None:
    for label, facts in channel_cases():
        channel, command = oracle_channel(facts)

        def detect(f: Facts = facts, c: str = channel) -> tuple[bool, str]:
            got = Product.detect_channel(f)
            return got == c, f"got={got!r} want={c!r}"

        def cmd(f: Facts = facts, c: str = channel, k: str | None = command) -> tuple[bool, str]:
            got = Product.upgrade_command(c, f.pacman_package)
            return got == k, f"got={got!r} want={k!r}"

        attempt(report, "G2", f"channel {label}", detect)
        attempt(report, "G2", f"command {label}", cmd)


def line_ok(line: str | None, command: str | None) -> bool:
    return bool(line) and "\n" not in line and NEWEST in line and (command is None or command in line)


def fresh_cache(cache: Path, fake: Fake, now: float, age_s: float) -> None:
    """Fill the cache by one real fetch, then age its file."""
    Product.reset()
    Product.release_line(fake.url, cache, channel_cases()[0][1], CURRENT, now)
    os.utime(cache, (now - age_s, now - age_s))
    Product.reset()


def g3(report: Report) -> None:
    fake = Fake()
    facts = Facts(frozen=True, exe="/home/u/bin/lilbee")
    command = oracle_channel(facts)[1]
    now = time.time()
    try:
        for mode in ("newer", "equal", "older", "prerelease"):
            def shows(m: str = mode) -> tuple[bool, str]:
                with tempfile.TemporaryDirectory() as d:
                    fake.mode, fake.requests = m, []
                    Product.reset()
                    got = Product.release_line(fake.url, Path(d) / "release.json", facts, CURRENT, now)
                    want = m == "newer"
                    return (line_ok(got, command) if want else got is None), f"line={got!r}"

            attempt(report, "G3", f"reply {mode}", shows)
        for mode in ("403", "404", "429", "500", "cut", "bad_json", "array", "no_tag", "tag_not_text", "tag_garbage", "empty"):
            def quiet(m: str = mode) -> tuple[bool, str]:
                with tempfile.TemporaryDirectory() as d:
                    fake.mode, fake.requests = m, []
                    Product.reset()
                    got = Product.release_line(fake.url, Path(d) / "release.json", facts, CURRENT, now)
                    return got is None and len(fake.requests) == 1, f"line={got!r} requests={len(fake.requests)}"

            attempt(report, "G3", f"reply {mode}: no line, no error, one request", quiet)

        def unreachable() -> tuple[bool, str]:
            with tempfile.TemporaryDirectory() as d:
                Product.reset()
                got = Product.release_line(closed_port_url(), Path(d) / "release.json", facts, CURRENT, now)
                return got is None, f"line={got!r}"

        attempt(report, "G3", "host unreachable: no line, no error", unreachable)

        def fresh_no_request() -> tuple[bool, str]:
            with tempfile.TemporaryDirectory() as d:
                cache = Path(d) / "release.json"
                fake.mode = "newer"
                fresh_cache(cache, fake, now, 3600)
                fake.requests = []
                got = Product.release_line(fake.url, cache, facts, CURRENT, now)
                return line_ok(got, command) and not fake.requests, f"line={got!r} requests={len(fake.requests)}"

        def stale_one_request() -> tuple[bool, str]:
            with tempfile.TemporaryDirectory() as d:
                cache = Path(d) / "release.json"
                fake.mode = "newer"
                fresh_cache(cache, fake, now, DAY_S + 60)
                fake.requests = []
                first = Product.release_line(fake.url, cache, facts, CURRENT, now)
                second = Product.release_line(fake.url, cache, facts, CURRENT, now)
                return line_ok(first, command) and len(fake.requests) == 1, f"requests={len(fake.requests)} second={second!r}"

        def stale_offline() -> tuple[bool, str]:
            with tempfile.TemporaryDirectory() as d:
                cache = Path(d) / "release.json"
                fake.mode = "newer"
                fresh_cache(cache, fake, now, DAY_S + 60)
                got = Product.release_line(closed_port_url(), cache, facts, CURRENT, now)
                return got is None, f"line={got!r}"

        def current_cache_newer_installed() -> tuple[bool, str]:
            with tempfile.TemporaryDirectory() as d:
                cache = Path(d) / "release.json"
                fake.mode = "newer"
                fresh_cache(cache, fake, now, 60)
                got = Product.release_line(fake.url, cache, facts, NEWEST, now)
                return got is None, f"line={got!r}"

        attempt(report, "G3", "fresh cache: line from the cache, no request", fresh_no_request)
        attempt(report, "G3", "stale cache: one request, then none in the same process", stale_one_request)
        attempt(report, "G3", "stale cache and no network: nothing shown", stale_offline)
        attempt(report, "G3", "cache names the running version: nothing shown", current_cache_newer_installed)

        def privacy() -> tuple[bool, str]:
            with tempfile.TemporaryDirectory() as d:
                fake.mode, fake.requests = "newer", []
                Product.reset()
                Product.release_line(fake.url, Path(d) / "release.json", facts, CURRENT, now)
                if len(fake.requests) != 1:
                    return False, f"requests={len(fake.requests)}"
                path, headers = fake.requests[0]
                extra = set(headers) - ALLOWED_HEADERS
                blob = (path + json.dumps(headers)).lower()
                leaks = [s for s in (CURRENT, os.getcwd(), d, os.environ.get("USER", "-user-"), os.uname().nodename) if s and s.lower() in blob]
                ok = path == "/repos/tobocop2/lilbee/releases/latest" and not extra and not leaks
                return ok, f"path={path!r} extra_headers={sorted(extra)} leaks={leaks}"

        attempt(report, "G3", "request sends no data about the user", privacy)
        report.open("G3", "fresh cache and no network", "issue says nothing; a day-old line from the cache is shown in the design")
        report.open("G3", "line shown at every command or once a day", "issue says 'one short line' and 'at most once a day'; design: once a day, kept in the cache file")
    finally:
        fake.stop()


def g4(report: Report) -> None:
    fake = Fake()
    now = time.time()
    try:
        for label, facts in channel_cases():
            def off(f: Facts = facts) -> tuple[bool, str]:
                with tempfile.TemporaryDirectory() as d:
                    fake.mode, fake.requests = "newer", []
                    Product.reset()
                    got = Product.release_line("", Path(d) / "release.json", f, CURRENT, now)
                    return got is None and not fake.requests, f"line={got!r} requests={len(fake.requests)}"

            attempt(report, "G4", f"url empty is off: {label}", off)

        def default_url() -> tuple[bool, str]:
            from lilbee.core.config import cfg

            got = getattr(cfg, "release_check_url", Absent)
            if got is Absent:
                raise Absent("contract symbol absent: cfg.release_check_url")
            return got == GITHUB_DEFAULT, f"default={got!r}"

        def parity() -> tuple[bool, str]:
            from lilbee.app.settings_map import SETTINGS_MAP

            d = SETTINGS_MAP.get("release_check_url")
            if d is None:
                raise Absent("contract symbol absent: settings_map entry release_check_url")
            docs = Path(__file__).resolve().parents[2] / "settings.md"
            text = docs.read_text(encoding="utf-8") if docs.exists() else ""
            ok = getattr(d, "writable", True) and "LILBEE_RELEASE_CHECK_URL" in text
            return ok, f"writable={getattr(d, 'writable', True)} in_docs={'LILBEE_RELEASE_CHECK_URL' in text}"

        attempt(report, "G4", "default is the public GitHub latest-release URL", default_url)
        attempt(report, "G4", "setting is writable and in docs/settings.md (env, config.toml, settings, REST, MCP)", parity)
    finally:
        fake.stop()


def run_cli(args: list[str], env: dict[str, str], tty_stderr: bool, timeout: float = 120) -> tuple[int | None, str, str]:
    """Run ``python -m lilbee`` with stderr on a pseudo terminal or a pipe."""
    if tty_stderr:
        master, slave = pty.openpty()
        proc = subprocess.Popen([sys.executable, "-B", "-m", "lilbee", *args], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=slave)
        os.close(slave)
        chunks: list[bytes] = []
        deadline = time.time() + timeout
        while proc.poll() is None and time.time() < deadline:
            if select.select([master], [], [], 0.2)[0]:
                try:
                    chunks.append(os.read(master, 65536))
                except OSError:
                    break
        while select.select([master], [], [], 0.2)[0]:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
        os.close(master)
        stdout = proc.stdout.read().decode(errors="replace") if proc.stdout else ""
        code = proc.poll()
        if code is None:
            proc.kill()
        return code, stdout, b"".join(chunks).decode(errors="replace")
    done = subprocess.run([sys.executable, "-B", "-m", "lilbee", *args], env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, text=True)
    return done.returncode, done.stdout, done.stderr


def cli_env(data: str, url: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LILBEE_")}
    env.update(LILBEE_DATA=data, HOME=data, LILBEE_NO_SPLASH="1", LILBEE_RELEASE_CHECK_URL=url, LILBEE_LAUNCHER_ACTIVE="1")
    return env


def g5(report: Report) -> None:
    fake = Fake()
    try:
        with tempfile.TemporaryDirectory() as d:
            env = cli_env(d, fake.url)
            npm_command = "npm install -g lilbee@latest"

            def shown() -> tuple[bool, str]:
                fake.mode, fake.requests = "newer", []
                code, _out, err = run_cli(["status"], env, True)
                lines = [x for x in err.splitlines() if NEWEST in x]
                return code == 0 and len(lines) == 1 and npm_command in lines[0], f"rc={code} matching_lines={len(lines)}"

            def json_quiet() -> tuple[bool, str]:
                fake.mode, fake.requests = "newer", []
                code, out, err = run_cli(["--json", "status"], env, True)
                try:
                    json.loads(out)
                    parsed = True
                except ValueError:
                    parsed = False
                return parsed and NEWEST not in err + out, f"rc={code} json_parses={parsed}"

            def piped_quiet() -> tuple[bool, str]:
                fake.mode, fake.requests = "newer", []
                code, _out, err = run_cli(["status"], env, False)
                return NEWEST not in err, f"rc={code}"

            def off_quiet() -> tuple[bool, str]:
                fake.mode, fake.requests = "newer", []
                code, _out, err = run_cli(["status"], {**env, "LILBEE_RELEASE_CHECK_URL": ""}, True)
                return NEWEST not in err and not fake.requests, f"rc={code} requests={len(fake.requests)}"

            def offline_quiet() -> tuple[bool, str]:
                code, _out, err = run_cli(["status"], {**env, "LILBEE_RELEASE_CHECK_URL": closed_port_url()}, True)
                return code == 0 and NEWEST not in err and "Error" not in err, f"rc={code}"

            attempt(report, "G5", "cli status on a terminal: one line with version and npm command", shown)
            attempt(report, "G5", "cli --json status: output parses, no line", json_quiet)
            attempt(report, "G5", "cli status with stderr piped: no line", piped_quiet)
            attempt(report, "G5", "cli status with the setting off: no line, no request", off_quiet)
            attempt(report, "G5", "cli status with no network: no line, exit 0, no error text", offline_quiet)

            for sub in ("mcp", "serve"):
                def server_quiet(s: str = sub) -> tuple[bool, str]:
                    fake.mode, fake.requests = "newer", []
                    proc = subprocess.Popen([sys.executable, "-B", "-m", "lilbee", s], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                    try:
                        _o, err = proc.communicate(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        _o, err = proc.communicate(timeout=30)
                    return NEWEST not in err.decode(errors="replace") and not fake.requests, f"requests={len(fake.requests)}"

                attempt(report, "G5", f"lilbee {sub}: no line, no request", server_quiet)
        attempt(report, "G5", "tui toast at 80x24", lambda: tui_row(fake, (80, 24)))
        attempt(report, "G5", "tui toast at 120x40", lambda: tui_row(fake, (120, 40)))
        attempt(report, "G5", "tui setting off: no toast, no request", lambda: tui_row(fake, (80, 24), off=True))
    finally:
        fake.stop()


def tui_row(fake: Fake, size: tuple[int, int], off: bool = False) -> tuple[bool, str]:
    """Open the test-host app with a fake release and read the toasts."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    Product._mod()
    from tests._lilbee_app_test_host import LilbeeAppHost  # noqa: PLC0415

    from lilbee.core.config import cfg

    async def run() -> list[str]:
        cfg.release_check_url = "" if off else fake.url
        os.environ["LILBEE_LAUNCHER_ACTIVE"] = "1"
        fake.mode, fake.requests = "newer", []
        Product.reset()
        app = LilbeeAppHost()
        async with app.run_test(size=size) as pilot:
            for _ in range(50):
                await pilot.pause(0.1)
                if any(NEWEST in n.message for n in app._notifications):
                    break
            return [n.message for n in app._notifications]

    toasts = asyncio.run(run())
    hit = [t for t in toasts if NEWEST in t]
    if off:
        return not hit and not fake.requests, f"toasts={len(hit)} requests={len(fake.requests)}"
    return len(hit) == 1 and "npm install -g lilbee@latest" in hit[0], f"toasts={len(hit)}"


def selftest_reference() -> None:
    """Install a small reference product so the harness plumbing runs without the real one."""
    import types

    import httpx

    mod = types.ModuleType(Product.MODULE)
    state: dict[str, bool] = {"done": False}

    class Chan:
        def __init__(self, value: str) -> None:
            self.value = value

    mod.detect_channel = lambda f: Chan(oracle_channel(f)[0])  # type: ignore[attr-defined]
    mod.upgrade_command = lambda c, pkg: oracle_channel(next(f for _, f in channel_cases() if oracle_channel(f)[0] == c and (pkg is None or f.pacman_package == pkg)))[1]  # type: ignore[attr-defined]
    mod.newer_release = oracle_newer  # type: ignore[attr-defined]

    def line(url: str, cache: Path, facts: Facts, current: str, now: float) -> str | None:
        if not url or state["done"]:
            return None
        state["done"] = True
        data = None
        if cache.exists() and now - cache.stat().st_mtime < DAY_S:
            data = json.loads(cache.read_text())
        else:
            try:
                r = httpx.get(url, timeout=5)
                r.raise_for_status()
                data = r.json()
                if not isinstance(data, dict) or not isinstance(data.get("tag_name"), str):
                    return None
                cache.write_text(json.dumps(data))
            except (httpx.HTTPError, ValueError, OSError):
                return None
        new = oracle_newer(current, data["tag_name"], bool(data.get("prerelease")), bool(data.get("draft")))
        cmd = oracle_channel(facts)[1]
        return f"lilbee {new} is out. Upgrade: {cmd}" if new and cmd else None

    mod.release_line = line  # type: ignore[attr-defined]
    mod.reset_release_check = lambda: state.update(done=False)  # type: ignore[attr-defined]
    sys.modules[Product.MODULE] = mod


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    report = Report()
    if args.selftest:
        selftest_reference()
    g1(report)
    g2(report)
    g3(report)
    if not args.selftest:
        g4(report)
        g5(report)
    return report.show()


if __name__ == "__main__":
    sys.exit(main())
