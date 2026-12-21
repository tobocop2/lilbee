"""Acceptance rows for #2353: lilbee detects newer engine packs and updates installed engines.

Run on a build host, with no network beyond 127.0.0.1:

    PYTHONPATH=<checkout>/src <venv>/bin/python -B accept_engine_updates.py [--seed N]

The rule is in rulings/2353.md. Every product symbol the rows need is named once, in
``Product`` below; a symbol that does not exist makes each row that needs it print RED with the
reason ``contract symbol absent``. A row prints GREEN only when the product did what the oracle
says. ``ORACLE`` is a short statement of the rule written here, not a copy of product code.

Groups:
  G1  decision table: every engine and cell, five installed states, ten index states.
  G2  index failures: a bad index leaves the compiled list in use and prints no error.
  G3  update run: digest, start, licence and removal order, through ``lilbee engine update``.
  G4  must not change: the compiled floor, ``engine list`` shape, and ``engine install`` checks.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import importlib
import json
import random
import re
import socketserver
import stat
import sys
import tempfile
import threading
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet
from packaging.version import Version

LILBEE_VERSION = "0.6.5"
IN_RANGE = ">=0.6,<0.7"
OUT_OF_RANGE = ">=0.9"
INSTALLED_STATES = ("current", "older", "newer_than_index", "missing", "corrupt")
INDEX_STATES = (
    "newer_in_range",
    "newer_out_of_range",
    "same_as_installed_only",
    "older_only",
    "other_cell_only",
    "newer_and_newest",
    "empty_list",
    "corrupt_json",
    "truncated",
    "bad_row",
)
BUILD_AT = re.compile(r"-(?P<n>\d+)\.(?P<backend>[a-z0-9_]+)-py3")


@dataclass
class Row:
    group: str
    name: str
    ok: bool
    why: str = ""


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)

    def add(self, group: str, name: str, ok: bool, why: str = "") -> None:
        self.rows.append(Row(group, name, ok, why))

    def show(self) -> int:
        for row in self.rows:
            print(f"{'GREEN' if row.ok else 'RED  '} {row.group} {row.name} {row.why}".rstrip())
        red = sum(not r.ok for r in self.rows)
        print(f"SUMMARY rows={len(self.rows)} green={len(self.rows) - red} red={red}")
        for group in sorted({r.group for r in self.rows}):
            mine = [r for r in self.rows if r.group == group]
            print(f"SUMMARY {group} rows={len(mine)} red={sum(not r.ok for r in mine)}")
        return 0


class Absent(Exception):
    """A symbol of the contract does not exist in the product under test."""


class Product:
    """The only place that names product symbols. Names are the contract of the fix lane."""

    @staticmethod
    def symbol(module: str, name: str) -> Any:
        try:
            return getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError) as error:
            raise Absent(f"contract symbol absent: {module}.{name}") from error

    def offer(
        self,
        rows: list[dict[str, Any]],
        engine: str,
        cell: str,
        installed: tuple[str, int] | None,
        lilbee_version: str,
    ) -> str | None:
        """The file name of the wheel offered as an update, else None."""
        fn = self.symbol("lilbee.providers.fleet.engine_index", "offer")
        found = fn(rows, engine, cell, installed, lilbee_version)
        return None if found is None else str(found["file"])

    def fetch_index(self, url: str) -> list[dict[str, Any]] | None:
        """The checked rows of the published list, or None for a list that cannot be used."""
        return self.symbol("lilbee.providers.fleet.engine_index", "fetch_index")(url)


def compiled_rows() -> list[dict[str, Any]]:
    from importlib import resources

    text = resources.files("lilbee.providers.fleet").joinpath("engine_packs.json").read_text("utf-8")
    return json.loads(text)


def wheel_parts(file: str) -> tuple[str, str, str, int, str]:
    """Engine slug, version, cell key, build number and backend of a wheel file name."""
    from lilbee.providers.fleet.engine_record import wheel_cell

    cell = wheel_cell(file, file)
    backend = BUILD_AT.search(file)
    assert backend is not None, file
    return cell.engine, cell.version, cell.key, cell.build, backend["backend"]


def with_build(file: str, number: int) -> str:
    return BUILD_AT.sub(lambda m: f"-{number}.{m['backend']}-py3", file, count=1)


def row_for(base: dict[str, Any], number: int, lilbee: str | None) -> dict[str, Any]:
    file = with_build(base["file"], number)
    row = {
        "file": file,
        "url": base["url"].rsplit("/", 1)[0] + "/" + file,
        "sha256": hashlib.sha256(file.encode()).hexdigest(),
        "size": base["size"],
    }
    if lilbee is not None:
        row["lilbee"] = lilbee
    return row


def order_key(version: str, build: int) -> tuple[Version, int]:
    """The oracle's order: the public version, then the build number."""
    return Version(version.split("+")[0]), build


class Oracle:
    """The rule of #2353 as a statement over plain data. It reads no product code."""

    @staticmethod
    def offer(
        rows: list[dict[str, Any]],
        engine: str,
        cell: str,
        installed: tuple[str, int] | None,
        lilbee_version: str,
    ) -> str | None:
        if installed is None:
            return None
        best: tuple[tuple[Version, int], str] | None = None
        for row in rows:
            row_engine, version, row_cell, build, _ = wheel_parts(row["file"])
            if (row_engine, row_cell) != (engine, cell):
                continue
            if row.get("lilbee") and lilbee_version not in SpecifierSet(row["lilbee"]):
                continue
            key = order_key(version, build)
            if best is None or key > best[0]:
                best = (key, row["file"])
        if best is None or best[0] <= order_key(*installed):
            return None
        return best[1]


def installed_pair(state: str, base: dict[str, Any]) -> tuple[str, int] | None:
    _, version, _, build, _ = wheel_parts(base["file"])
    pair = {
        "current": (version, build + 2),
        "older": (version, max(build - 1, 0)),
        "newer_than_index": (version, build + 9),
    }
    return pair.get(state)


def index_for(state: str, base: dict[str, Any]) -> list[dict[str, Any]] | str:
    """The published list of one index state; a str is raw text the server sends as is."""
    top = wheel_parts(base["file"])[3] + 2
    stem = base["file"].rsplit("-", 1)[0]
    elsewhere = "manylinux_2_34_x86_64" if "win_amd64" in base["file"] else "win_amd64"
    other = dict(base, file=f"{stem}-{elsewhere}.whl")
    table: dict[str, Callable[[], list[dict[str, Any]] | str]] = {
        "newer_in_range": lambda: [row_for(base, top + 1, IN_RANGE)],
        "newer_out_of_range": lambda: [row_for(base, top + 1, OUT_OF_RANGE)],
        "same_as_installed_only": lambda: [row_for(base, top, None)],
        "older_only": lambda: [row_for(base, 1, None)],
        "other_cell_only": lambda: [row_for(other, top + 1, None)],
        "newer_and_newest": lambda: [row_for(base, top + 1, None), row_for(base, top + 3, None)],
        "empty_list": lambda: [],
        "corrupt_json": lambda: "{not json",
        "truncated": lambda: json.dumps([row_for(base, top + 1, None)])[:40],
        "bad_row": lambda: [dict(row_for(base, top + 1, None), sha256="xyz")],
    }
    return table[state]()


def cells(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The highest-build compiled row of each engine and cell."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        engine, _, key, build, _ = wheel_parts(row["file"])
        old = best.get((engine, key))
        if old is None or build > wheel_parts(old["file"])[3]:
            best[(engine, key)] = row
    return list(best.values())


def group_decision_table(report: Report, product: Product, compiled: list[dict[str, Any]]) -> None:
    for base in cells(compiled):
        engine, _, key, _, _ = wheel_parts(base["file"])
        for installed_state in INSTALLED_STATES:
            installed = installed_pair(installed_state, base)
            for index_state in INDEX_STATES:
                index = index_for(index_state, base)
                rows = index if isinstance(index, list) else []
                want = Oracle.offer(rows, engine, key, installed, LILBEE_VERSION)
                name = f"{engine}/{key}/{installed_state}/{index_state}"
                try:
                    got = product.offer(rows, engine, key, installed, LILBEE_VERSION)
                except Absent as error:
                    report.add("G1", name, False, str(error))
                    continue
                report.add("G1", name, got == want, f"want={want} got={got}")


class IndexServer:
    """A local server for the published list: one body per path, or a status, or a cut stream."""

    def __init__(self) -> None:
        self.bodies: dict[str, tuple[int, str, bool]] = {}
        self.blobs: dict[str, bytes] = {}
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                status, body, cut = outer.bodies.get(self.path, (404, "", False))
                raw = outer.blobs.get(self.path, body.encode())
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw) + (50 if cut else 0)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args: object) -> None:
                return

        self.httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def put(self, path: str, status: int, body: str, cut: bool = False) -> str:
        self.bodies[path] = (status, body, cut)
        return self.base + path

    def close(self) -> None:
        self.httpd.shutdown()


def group_index_failures(report: Report, product: Product, server: IndexServer) -> None:
    good = json.dumps([row_for(cells(compiled_rows())[0], 99, None)])
    modes: dict[str, tuple[int, str, bool]] = {
        "http_429": (429, "slow down", False),
        "http_403_rate_limit": (403, "rate limit", False),
        "http_404": (404, "", False),
        "http_500": (500, "boom", False),
        "corrupt_json": (200, "{not json", False),
        "truncated_stream": (200, good, True),
        "empty_body": (200, "", False),
        "not_a_list": (200, "{}", False),
        "valid": (200, good, False),
    }
    for mode, (status, body, cut) in modes.items():
        url = server.put(f"/{mode}/engine_packs.json", status, body, cut)
        want_rows = mode == "valid"
        try:
            got = product.fetch_index(url)
        except Absent as error:
            report.add("G2", f"{mode}/fetch", False, str(error))
        except Exception as error:  # noqa: BLE001 - a raise is the defect this row names
            report.add("G2", f"{mode}/fetch", False, f"raised {type(error).__name__}")
        else:
            report.add("G2", f"{mode}/fetch", (got is not None) == want_rows, f"got={got!r}"[:80])
    dead = "http://127.0.0.1:9/engine_packs.json"
    try:
        got = product.fetch_index(dead)
        report.add("G2", "unreachable/fetch", got is None, f"got={got!r}"[:80])
    except Absent as error:
        report.add("G2", "unreachable/fetch", False, str(error))
    except Exception as error:  # noqa: BLE001
        report.add("G2", "unreachable/fetch", False, f"raised {type(error).__name__}")


@dataclass
class Sandbox:
    """A models folder and a fake engine wheel; the engine is tei, whose pin names the tool."""

    root: Path
    engine: str = "tei"

    def lock(self, version: str, sha: str = "0" * 64) -> Any:
        from lilbee.providers.fleet.engine_store import PinLock

        return PinLock(self.engine, version, "cpu", {}, ("MIT",), sha, "text-embeddings-router")

    def wheel(self, version: str, log: Path, old_dir: Path, ok_start: bool = True) -> Path:
        """A wheel whose server logs, at start, whether the old build folder still exists."""
        path = self.root / f"tei-{version}.whl"
        script = (
            "#!/bin/sh\n"
            f'if [ -d "{old_dir}" ]; then echo "start old=present" >> "{log}"; '
            f'else echo "start old=gone" >> "{log}"; fi\n'
            f"exit {0 if ok_start else 1}\n"
        )
        meta = "Metadata-Version: 2.4\nName: lilbee-engine-tei\nVersion: 1\nLicense-Expression: MIT\n"
        with zipfile.ZipFile(path, "w") as archive:
            info = zipfile.ZipInfo("lilbee_engine_tei/bin/text-embeddings-router")
            info.external_attr = (stat.S_IFREG | 0o755) << 16
            archive.writestr(info, script)
            archive.writestr("lilbee_engine_tei-1.dist-info/METADATA", meta)
        return path

    def install_old(self, models: Path, version: str) -> Path:
        from lilbee.providers.fleet.engine_store import EngineStore, engines_root

        log = self.root / "old.log"
        wheel = self.wheel(version, log, self.root / "none")
        sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
        build = EngineStore(engines_root(models)).install_from_wheel(self.lock(version, sha), wheel)
        self.stamp_pin_digest(build)
        return build

    def stamp_pin_digest(self, build: Path) -> None:
        """Write the compiled pin's digest into the record: the list counts a build by that digest."""
        from lilbee.providers.fleet.engine_manifest import MANIFESTS

        cells = MANIFESTS[self.engine]["1.9.4"]
        digest = cells["linux-x86_64-cpu"]["sha256"]
        record = build / "ENGINE-RECORD.json"
        data = json.loads(record.read_text(encoding="utf-8"))
        data["sha256"] = digest
        record.write_text(json.dumps(data), encoding="utf-8")


def json_of(output: str) -> Any:
    """The JSON object of a command's output; log lines before it are skipped."""
    return json.loads(output[output.index('{"') :])


def group_update_run(report: Report) -> None:
    """Rows that drive ``lilbee engine update``. Each fails at the base: the command is absent."""
    from typer.testing import CliRunner

    from lilbee.cli import app
    from lilbee.core.config import cfg

    runner = CliRunner()
    server = IndexServer()
    packs = Product.symbol("lilbee.providers.fleet.engine_record", "PACKAGES_URL")
    scenarios = ("success", "digest_mismatch", "start_fails", "licence_refused")
    try:
        for scenario in scenarios:
            run_update_scenario(report, runner, app, cfg, server, packs, scenario)
    finally:
        server.close()


def run_update_scenario(
    report: Report, runner: Any, app: Any, cfg: Any, server: IndexServer, packs: str, scenario: str
) -> None:
    """One installed tei build 1.9.4 and one published 1.9.5 on a fake release server."""
    import lilbee.providers.fleet.engine_record as record
    import lilbee.providers.fleet.engine_store as store_module

    with tempfile.TemporaryDirectory(prefix="accept2353-") as tmp:
        root = Path(tmp)
        models = root / "models"
        box = Sandbox(root)
        old = box.install_old(models, "1.9.4")
        log = root / "start.log"
        wheel = box.wheel("1.9.5", log, old, scenario != "start_fails")
        if scenario == "licence_refused":
            wheel = rewrite_licence(wheel, "GPL-3.0-only")
        data = wheel.read_bytes()
        name = "lilbee_engine_tei-1.9.5-1.cpu-py3-none-manylinux_2_34_x86_64.whl"
        digest = "f" * 64 if scenario == "digest_mismatch" else hashlib.sha256(data).hexdigest()
        base = server.base + "/packs/"
        server.bodies["/packs/" + name] = (200, "", False)
        server.blobs["/packs/" + name] = data
        row = {"file": name, "url": base + name, "sha256": digest, "size": len(data)}
        index = server.put("/idx/engine_packs.json", 200, json.dumps([row]))
        saved = (cfg.models_dir, packs)
        cfg.models_dir = models
        record.PACKAGES_URL = base
        store_module.PACKAGES_URL = base
        try:
            try:
                cfg.engine_index_url = index
            except (AttributeError, ValueError) as error:
                report.add("G3", scenario, False, f"contract symbol absent: cfg.engine_index_url {error}"[:90])
                return
            result = runner.invoke(app, ["engine", "update", "tei"])
        finally:
            cfg.models_dir = saved[0]
            record.PACKAGES_URL = saved[1]
            store_module.PACKAGES_URL = saved[1]
        old_kept = old.exists()
        new_dir = models / "engines" / "tei" / "1.9.5-cpu"
        lines = log.read_text().splitlines() if log.exists() else []
        known = result.exit_code != 2 and "No such command" not in result.output
        if scenario == "success":
            good = known and new_dir.exists() and not old_kept and lines[:1] == ["start old=present"]
        else:
            good = known and old_kept and not new_dir.exists()
        report.add("G3", scenario, good, f"rc={result.exit_code} old_kept={old_kept}")


def rewrite_licence(wheel: Path, licence: str) -> Path:
    out = wheel.with_name("licence-" + wheel.name)
    with zipfile.ZipFile(wheel) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            if info.filename.endswith("METADATA"):
                data = data.replace(b"License-Expression: MIT", f"License-Expression: {licence}".encode())
            dst.writestr(info, data)
    return out


def group_unchanged(report: Report, compiled: list[dict[str, Any]]) -> None:
    from typer.testing import CliRunner

    from lilbee.cli import app
    from lilbee.core.config import cfg
    from lilbee.providers.fleet.engine_record import build_manifests, load_manifests

    report.add("G4", "compiled_record_parses", bool(build_manifests(compiled)), "")
    report.add("G4", "compiled_manifest_loads", bool(load_manifests()), "")
    with tempfile.TemporaryDirectory(prefix="accept2353-") as tmp:
        root = Path(tmp)
        models = root / "models"
        saved = cfg.models_dir
        cfg.models_dir = models
        try:
            Sandbox(root).install_old(models, "1.9.4")
            result = CliRunner().invoke(app, ["--json", "engine", "list"])
        finally:
            cfg.models_dir = saved
        keys = set(json_of(result.output)) if result.exit_code == 0 else set()
        want = {"builds", "damaged", "not_installed", "experimental", "engines_folder"}
        report.add("G4", "list_json_keys_kept", want <= keys, f"rc={result.exit_code} keys={sorted(keys)}")
        listed = json_of(result.output)["builds"] if result.exit_code == 0 else []
        absent = json_of(result.output)["not_installed"] if result.exit_code == 0 else ["?"]
        report.add("G4", "list_counts_the_pinned_build_installed", "tei" not in absent, f"{absent}")
        build = listed[0] if listed else {}
        report.add(
            "G4",
            "list_build_fields_kept",
            {"engine", "version", "backend"} <= set(build),
            f"builds={len(listed)} out={result.output[:120]!r}",
        )
    with tempfile.TemporaryDirectory(prefix="accept2353-") as tmp:
        box = Sandbox(Path(tmp))
        wheel = box.wheel("1.0.0", Path(tmp) / "x.log", Path(tmp) / "none")
        from lilbee.providers.fleet.engine_store import ChecksumError, EngineStore

        store = EngineStore(Path(tmp) / "engines")
        try:
            store.install_from_wheel(box.lock("1.0.0", "0" * 64), wheel)
            refused = False
        except ChecksumError:
            refused = True
        report.add("G4", "install_refuses_digest_mismatch", refused, "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2353)
    parser.add_argument("--selftest", action="store_true", help="run G1 against the oracle itself")
    args = parser.parse_args()
    random.seed(args.seed)
    report = Report()
    compiled = compiled_rows()
    product = Product()
    if args.selftest:
        offered = {"yes": 0, "no": 0}

        def stand_in(rows: Any, engine: str, cell: str, installed: Any, lilbee: str) -> str | None:
            found = Oracle.offer(rows, engine, cell, installed, lilbee)
            offered["no" if found is None else "yes"] += 1
            return found

        product.offer = stand_in  # type: ignore[method-assign]
        group_decision_table(report, product, compiled)
        print(f"SELFTEST offered={offered}")
        report.show()
        return 0
    group_decision_table(report, product, compiled)
    server = IndexServer()
    try:
        group_index_failures(report, product, server)
    finally:
        server.close()
    for step in (group_update_run, lambda r: group_unchanged(r, compiled)):
        try:
            step(report)
        except Exception as error:  # noqa: BLE001 - a harness fault is a red row, not a crash
            report.add("HARNESS", getattr(step, "__name__", "step"), False, repr(error)[:160])
    report.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
