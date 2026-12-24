"""The scripts that put the released tools and their licence texts into an engine build."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_NOTICES = "tools/wheel-build/tool-notices"


def _load(name: str, folder: str = "tools") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _ROOT / folder / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gen = _load("gen_engine_pins")
fetch = _load("fetch_engine_tools")
npm = _load("collect_npm_licences", "tools/wheel-build")

_BODY = b"the program"


def _tar_bytes(name: str) -> bytes:
    held = io.BytesIO()
    with tarfile.open(fileobj=held, mode="w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(_BODY)
        archive.addfile(info, io.BytesIO(_BODY))
    return held.getvalue()


def _zip_bytes(name: str) -> bytes:
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as archive:
        archive.writestr(name, _BODY)
    return held.getvalue()


@pytest.mark.parametrize(
    ("system", "machine", "cell"),
    [
        ("Linux", "x86_64", "linux-x86_64"),
        ("Linux", "aarch64", "linux-arm64"),
        ("Darwin", "arm64", "macos-arm64"),
        ("Darwin", "x86_64", "macos-x86_64"),
        ("Windows", "AMD64", "windows-x86_64"),
        ("Linux", "amd64", "linux-x86_64"),
    ],
)
def test_the_host_gets_the_cell_of_the_pin_tables(system: str, machine: str, cell: str) -> None:
    assert fetch.host_cell(system, machine) == cell


def test_a_computer_with_no_download_is_named() -> None:
    with pytest.raises(SystemExit, match="no pinned download for plan9-x86_64"):
        fetch.host_cell("plan9", "x86_64")


@pytest.mark.parametrize(
    ("filename", "data", "binary"),
    [
        ("tool.tar.gz", _tar_bytes("llama-swap"), "llama-swap"),
        ("tool.zip", _zip_bytes("llama-swap.exe"), "llama-swap.exe"),
        ("gguf-parser-linux-amd64", _BODY, "gguf-parser"),
    ],
    ids=["tar", "zip", "bare"],
)
def test_the_program_comes_out_of_each_form_of_release_file(
    filename: str, data: bytes, binary: str
) -> None:
    assert fetch.program(filename, data, binary) == _BODY


def test_a_tar_entry_that_is_no_file_is_refused() -> None:
    held = io.BytesIO()
    with tarfile.open(fileobj=held, mode="w:gz") as archive:
        info = tarfile.TarInfo("llama-swap")
        info.type = tarfile.DIRTYPE
        archive.addfile(info)
    with pytest.raises(SystemExit, match="holds no file llama-swap"):
        fetch.program("tool.tar.gz", held.getvalue(), "llama-swap")


def test_the_download_reads_what_curl_wrote(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[list[str]] = []

    def curl(argv: list[str], *, check: bool) -> None:
        ran.append(argv)
        Path(argv[argv.index("--output") + 1]).write_bytes(_BODY)

    monkeypatch.setattr(subprocess, "run", curl)
    assert fetch.download("https://example.invalid/file") == _BODY
    assert ran[0][0] == "curl"
    assert "--fail" in ran[0]
    assert ran[0][-1] == "https://example.invalid/file"


def _pins(cell: str, parser: bytes, router: bytes) -> dict[str, str]:
    pins = gen.read_pins(_ROOT)
    suffix = cell.upper().replace("-", "_")
    pins[f"GGUF_PARSER_{suffix}_SHA256"] = hashlib.sha256(parser).hexdigest()
    pins[f"LLAMA_SWAP_{suffix}_SHA256"] = hashlib.sha256(router).hexdigest()
    return pins


def test_both_tools_are_written_from_their_pinned_release_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    router = _tar_bytes("llama-swap")
    urls: list[str] = []

    def download(url: str) -> bytes:
        urls.append(url)
        return router if url.endswith(".tar.gz") else _BODY

    pins = _pins("linux-x86_64", _BODY, router)
    monkeypatch.setattr(fetch, "read_pins", lambda _root: pins)
    monkeypatch.setattr(fetch, "download", download)
    monkeypatch.setattr(fetch.platform, "system", lambda: "Linux")
    monkeypatch.setattr(fetch.platform, "machine", lambda: "x86_64")
    monkeypatch.delenv("TARGET_ARCH", raising=False)
    folder = tmp_path / "bin"
    assert fetch.main([str(folder)]) == 0
    assert sorted(path.name for path in folder.iterdir()) == ["gguf-parser", "llama-swap"]
    assert (folder / "llama-swap").read_bytes() == _BODY
    version = pins["ENGINE_GGUF_PARSER_REF"]
    assert (
        f"https://github.com/gpustack/gguf-parser-go/releases/download/{version}/"
        "gguf-parser-linux-amd64"
    ) in urls
    assert "gguf-parser-linux-amd64" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "target", "cell"),
    [
        (["--cell", "windows-x86_64"], "", "windows-x86_64"),
        ([], "aarch64", "linux-arm64"),
    ],
    ids=["named-cell", "target-arch"],
)
def test_the_cell_argument_and_target_arch_choose_the_files(
    args: list[str],
    target: str,
    cell: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(fetch, "fetch", lambda tool, pins, cell, folder: seen.append(cell))
    monkeypatch.setattr(fetch.platform, "system", lambda: "Linux")
    monkeypatch.setenv("TARGET_ARCH", target)
    assert fetch.main([*args, str(tmp_path / "bin")]) == 0
    assert seen == [cell, cell]


def test_a_download_with_another_sha256_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins = _pins("linux-x86_64", _BODY, _BODY)
    monkeypatch.setattr(fetch, "download", lambda _url: b"other bytes")
    with pytest.raises(SystemExit, match="the pin is"):
        fetch.fetch(gen.GGUF_PARSER, pins, "linux-x86_64", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_notices_of_other_versions_than_the_pins_are_a_fault(tmp_path: Path) -> None:
    for source in gen.pin_files(_ROOT):
        target = tmp_path / source.relative_to(_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    missing = gen.notices_fault(tmp_path)
    assert missing is not None
    assert "belong to no version" in missing
    pins = gen.read_pins(tmp_path)
    notices = tmp_path / _NOTICES / "pins.env"
    shutil.copytree(_ROOT / _NOTICES, notices.parent)
    notices.write_text(
        f"ENGINE_LLAMA_SWAP_VERSION=v1\nENGINE_GGUF_PARSER_REF={pins['ENGINE_GGUF_PARSER_REF']}\n",
        encoding="utf-8",
    )
    stale = gen.notices_fault(tmp_path)
    assert stale is not None
    assert "ENGINE_LLAMA_SWAP_VERSION=v1" in stale
    assert "collect_tool_notices.sh" in stale
    notices.write_text(
        f"ENGINE_LLAMA_SWAP_VERSION={pins['ENGINE_LLAMA_SWAP_VERSION']}\n"
        f"ENGINE_GGUF_PARSER_REF={pins['ENGINE_GGUF_PARSER_REF']}\n",
        encoding="utf-8",
    )
    assert gen.notices_fault(tmp_path) is None


def _one_module_text(folder: Path) -> None:
    next(p for p in (folder / "files" / "THIRD-PARTY").rglob("*") if p.is_file()).unlink()


@pytest.mark.parametrize(
    "damage",
    [
        _one_module_text,
        lambda folder: shutil.rmtree(folder / "files" / "THIRD-PARTY"),
        lambda folder: shutil.rmtree(folder / "files"),
        lambda folder: (folder / "licences.txt").unlink(),
        lambda folder: (folder / "files.txt").unlink(),
        lambda folder: (folder / "files" / "LICENSE-new").write_text("x", encoding="utf-8"),
    ],
    ids=["one-module", "third-party", "files", "expression", "list", "unlisted"],
)
def test_a_licence_text_that_is_missing_or_unlisted_is_a_fault(
    damage: Callable[[Path], object], tmp_path: Path
) -> None:
    for source in gen.pin_files(_ROOT):
        target = tmp_path / source.relative_to(_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    shutil.copytree(_ROOT / _NOTICES, tmp_path / _NOTICES)
    assert gen.notices_fault(tmp_path) is None
    damage(tmp_path / _NOTICES)
    fault = gen.notices_fault(tmp_path)
    assert fault is not None
    assert "differ from files.txt" in fault


def test_the_notices_in_the_repository_belong_to_the_pins() -> None:
    assert gen.notices_fault(_ROOT) is None


def _package(ui: Path, folder: str, *, licence: str | None = "MIT", text: str = "text") -> None:
    home = ui / "node_modules" / folder
    home.mkdir(parents=True, exist_ok=True)
    meta = {"name": folder.rsplit("node_modules/", 1)[-1], "version": "1.0.0"}
    if licence is not None:
        meta["license"] = licence
    (home / "package.json").write_text(json.dumps(meta), encoding="utf-8")
    if text:
        (home / "LICENSE").write_text(text, encoding="utf-8")


def _page(tmp_path: Path, sources: list[str]) -> list[str]:
    """A built page whose one source map names *sources*; the arguments of the script."""
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "page.js.map").write_text(json.dumps({"sources": sources}), encoding="utf-8")
    (tmp_path / "ui" / "src").mkdir(parents=True, exist_ok=True)
    return [str(tmp_path / name) for name in ("ui", "dist", "out", "names")]


def test_each_package_of_the_scripts_and_the_styles_gets_its_licence(tmp_path: Path) -> None:
    ui = tmp_path / "ui"
    for folder in ("plain", "@scope/part", "outer/node_modules/inner", "styled", "sheet"):
        _package(ui, folder)
    args = _page(
        tmp_path,
        [
            "../node_modules/plain/index.js",
            "../node_modules/@scope/part/dist/a.js",
            "../node_modules/outer/node_modules/inner/b.js",
            "../src/app.ts",
        ],
    )
    (ui / "src" / "app.css").write_text('@import "styled";\n', encoding="utf-8")
    (ui / "src" / "page.ts").write_text(
        'import "sheet/dist/sheet.css";\nimport "./local.css";\nimport "plain";\n',
        encoding="utf-8",
    )
    (ui / "src" / "note.md").write_text('@import "ignored";\n', encoding="utf-8")
    assert npm.main(args) == 0
    out = tmp_path / "out"
    assert sorted(path.relative_to(out).as_posix() for path in out.rglob("LICENSE")) == [
        "@scope/part@1.0.0/LICENSE",
        "inner@1.0.0/LICENSE",
        "plain@1.0.0/LICENSE",
        "sheet@1.0.0/LICENSE",
        "styled@1.0.0/LICENSE",
    ]
    assert (tmp_path / "names").read_text(encoding="utf-8") == "MIT\n" * 5


def test_a_page_whose_maps_name_no_package_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="name no package"):
        npm.main(_page(tmp_path, ["../src/app.ts"]))


def test_a_release_with_no_licence_file_takes_the_supplied_text(tmp_path: Path) -> None:
    ui = tmp_path / "ui"
    _package(ui, "remark-math", text="")
    assert npm.main(_page(tmp_path, ["../node_modules/remark-math/index.js"])) == 0
    copied = tmp_path / "out" / "remark-math@1.0.0" / "remark-math.txt"
    assert "Permission is hereby granted" in copied.read_text(encoding="utf-8")


def test_a_package_that_states_no_licence_but_holds_the_mit_grant_is_mit(tmp_path: Path) -> None:
    ui = tmp_path / "ui"
    _package(ui, "plain", licence=None, text="Permission is hereby granted, free of charge")
    assert npm.collect(ui / "node_modules" / "plain", tmp_path / "out") == "MIT"


@pytest.mark.parametrize(
    ("licence", "text", "message"),
    [
        ("MIT", "", "has no licence file"),
        ("GPL-3.0", "text", "'GPL-3.0', which is not permitted"),
        (None, "All rights reserved.", "'', which is not permitted"),
    ],
    ids=["no-text", "not-permitted", "unstated"],
)
def test_a_package_that_cannot_be_redistributed_stops_the_collection(
    licence: str | None, text: str, message: str, tmp_path: Path
) -> None:
    ui = tmp_path / "ui"
    _package(ui, "plain", licence=licence, text=text)
    with pytest.raises(SystemExit, match=message):
        npm.collect(ui / "node_modules" / "plain", tmp_path / "out")
