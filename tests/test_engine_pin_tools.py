"""The tools that keep every copy of an engine pin, and move the pins to new releases."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_COPIES = (
    "src/lilbee/_generated/engine_pins.py",
    "packaging/engine-wheel/lilbee_engine_llama_cpp/pins.py",
    "docs/engines/install.md",
    "engine-pins.json",
)
_NOTICE_PINS = "tools/wheel-build/tool-notices/pins.env"
_API = "https://api.github.com/repos"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gen = _load("gen_engine_pins")
_load("github_api")
bump = _load("bump_engine_pins")
unpublished = _load("unpublished_packs")


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the pin files and of every file that copies a pin."""
    mlx_lock = gen.read_pins(_ROOT)["MLX_REQUIREMENTS"]
    for source in [
        *gen.pin_files(_ROOT),
        *(_ROOT / name for name in (*_COPIES, mlx_lock)),
    ]:
        target = tmp_path / source.relative_to(_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    notices = Path(_NOTICE_PINS).parent
    shutil.copytree(_ROOT / notices, tmp_path / notices)
    monkeypatch.setattr(gen, "_ROOT", tmp_path)
    monkeypatch.setattr(bump, "_ROOT", tmp_path)
    monkeypatch.setattr(unpublished, "_ROOT", tmp_path)
    return tmp_path


def _set(tree: Path, **values: str) -> None:
    for path in gen.pin_files(tree):
        lines = path.read_text(encoding="utf-8").splitlines()
        new = [
            f"{key}={values[key]}" if (key := line.partition("=")[0]) in values else line
            for line in lines
        ]
        path.write_text("\n".join(new) + "\n", encoding="utf-8")


def _serve(monkeypatch: pytest.MonkeyPatch, answers: dict[str, Any]) -> list[dict[str, str]]:
    """Answer each request from *answers*; an ``int`` is a status, ``bytes`` a file."""
    seen: list[dict[str, str]] = []

    def get(url: str, *, headers: dict[str, str], **_: object) -> httpx.Response:
        seen.append({"url": url, **headers})
        answer = answers[url]
        request = httpx.Request("GET", url)
        if isinstance(answer, int):
            return httpx.Response(answer, request=request)
        if isinstance(answer, bytes):
            return httpx.Response(200, content=answer, request=request)
        if isinstance(answer, str):
            return httpx.Response(200, text=answer, request=request)
        return httpx.Response(200, json=answer, request=request)

    monkeypatch.setattr(bump.httpx, "get", get)
    return seen


def _release(tag: str, *names: str, **extra: object) -> dict[str, Any]:
    assets = [
        {"name": name, "size": 7, "digest": "sha256:" + "a" * 64, "browser_download_url": name}
        for name in names
    ]
    return {"tag_name": tag, "draft": False, "prerelease": False, "assets": assets, **extra}


def _releases(repo: str, *releases: dict[str, Any]) -> dict[str, Any]:
    return {f"{_API}/{repo}/releases?per_page=100": list(releases)}


def _pypi(name: str, **releases: list[dict[str, Any]]) -> dict[str, Any]:
    return {f"https://pypi.org/pypi/{name}/json": {"releases": releases}}


def _file(name: str, yanked: bool = False) -> dict[str, Any]:
    return {
        "filename": name,
        "url": f"https://files.example/{name}",
        "yanked": yanked,
        "digests": {"sha256": "b" * 64},
    }


def test_the_committed_copies_follow_the_pin_files() -> None:
    assert gen.main(["--check"]) == 0


def test_every_copy_takes_the_values_of_the_pin_files(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _set(
        tree,
        TEI_TAG="v7.8.9",
        ENGINE_LLAMA_SWAP_VERSION="v999",
        LLAMA_SWAP_LINUX_X86_64_SIZE="5",
        LEMONADE_FLM_TAG="v8.8.8",
        ENGINE_GGUF_PARSER_REF="v7.7.7",
        GGUF_PARSER_WINDOWS_X86_64_SIZE="6",
        OVMS_VERSION="2031.1.0",
        OVMS_TAG="v2031.1.0",
    )
    assert gen.main(["--check"]) == 1
    assert "engine_pins.py is out of date; run: make engine-pins" in capsys.readouterr().err
    assert gen.main([]) == 0
    module = (tree / _COPIES[0]).read_text(encoding="utf-8")
    assert 'TEI_VERSION = "7.8.9"' in module
    assert '"llama-swap_999_linux_amd64.tar.gz",' in module
    assert "        5,\n" in module
    assert 'GGUF_PARSER_VERSION = "v7.7.7"' in module
    assert '"gguf-parser-windows-amd64.exe",' in module
    assert "        6,\n" in module
    assert "+swap-v999+" in (tree / _COPIES[1]).read_text(encoding="utf-8")
    guide = (tree / _COPIES[2]).read_text(encoding="utf-8")
    assert "`llama-swap_999_linux_amd64.tar.gz`" in guide
    assert "(https://github.com/ROCm/FastFlowLM/blob/v8.8.8/TERMS.md)" in guide
    release = "https://github.com/openvinotoolkit/model_server/releases/tag/v2031.1.0"
    assert f"[2031.1.0 release]({release})" in guide
    capsys.readouterr()
    assert gen.main(["--check"]) == 1
    assert "collect_tool_notices.sh" in capsys.readouterr().err
    (tree / _NOTICE_PINS).write_text(
        "ENGINE_LLAMA_SWAP_VERSION=v999\nENGINE_GGUF_PARSER_REF=v7.7.7\n", encoding="utf-8"
    )
    assert gen.main(["--check"]) == 0


def test_the_pins_file_holds_the_recipe_variables_of_each_engine(tree: Path) -> None:
    commit = "a1b2c3d4e5f6" + "0" * 28
    _set(
        tree,
        ENGINE_LLAMA_CPP_REPO="https://github.com/fork/llama.cpp.git",
        ENGINE_LLAMA_CPP_REF="memory-1",
        LLAMA_PACK_TAG="b77",
        MISTRALRS_REPO="org/mistral.rs",
        MISTRALRS_TAG="v2.3.4",
        TEI_REPO="org/tei",
        TEI_TAG="v5.6.7",
        IK_LLAMA_REPO="org/ik_llama.cpp",
        IK_LLAMA_COMMIT=commit,
        MLX_LM_VERSION="1.1.1",
        OVMS_VERSION="2.2.2",
        LEMONADE_VERSION="3.3.3",
    )
    assert gen.main([]) == 0
    written = json.loads((tree / "engine-pins.json").read_text(encoding="utf-8"))
    assert written == {
        "llama": {
            "UPSTREAM_REPO": "fork/llama.cpp",
            "UPSTREAM_TAG": "memory-1",
            "PACK_VERSION": "1.77.1",
        },
        "mistralrs": {
            "MISTRALRS_REPO": "org/mistral.rs",
            "MISTRALRS_TAG": "v2.3.4",
            "PACK_VERSION": "2.3.4",
        },
        "tei": {
            "TEI_REPO": "https://github.com/org/tei.git",
            "TEI_TAG": "v5.6.7",
            "WHEEL_VERSION": "5.6.7",
            "PACK_VERSION": "5.6.7",
        },
        "ik": {
            "UPSTREAM_REPO": "org/ik_llama.cpp",
            "UPSTREAM_COMMIT": commit,
            "PACK_VERSION": "0+gita1b2c3d4e5f6",
        },
        "mlx": {"PACK_VERSION": "1.1.1"},
        "ovms": {"PACK_VERSION": "2.2.2"},
        "lemonade": {"PACK_VERSION": "3.3.3"},
    }
    module = (tree / _COPIES[0]).read_text(encoding="utf-8")
    assert 'LLAMA_PACK_VERSION = "1.77.1"' in module
    assert 'IK_LLAMA_PACK_VERSION = "0+gita1b2c3d4e5f6"' in module


@pytest.mark.parametrize(
    "key",
    [
        "ENGINE_LLAMA_CPP_REF",
        "LLAMA_PACK_TAG",
        "MISTRALRS_TAG",
        "TEI_TAG",
        "IK_LLAMA_COMMIT",
        "MLX_LM_VERSION",
        "OVMS_VERSION",
        "LEMONADE_VERSION",
    ],
)
def test_a_stale_pins_file_is_named_by_the_check(
    tree: Path, capsys: pytest.CaptureFixture[str], key: str
) -> None:
    moved = {"LLAMA_PACK_TAG": "b999999", "IK_LLAMA_COMMIT": "f" * 40}
    _set(tree, **{key: moved.get(key, "v99.99.99")})
    assert gen.main(["--check"]) == 1
    assert "engine-pins.json is out of date" in capsys.readouterr().err


@pytest.mark.parametrize("release", ["13614", "b13614-rc", ""])
def test_a_llama_release_that_is_not_a_tag_is_refused(tree: Path, release: str) -> None:
    _set(tree, LLAMA_PACK_TAG=release)
    with pytest.raises(SystemExit, match="LLAMA_PACK_TAG"):
        gen.main(["--check"])


def test_an_empty_pack_value_is_refused(tree: Path) -> None:
    _set(tree, MLX_LM_VERSION="")
    with pytest.raises(SystemExit, match="the mlx pack has no value for PACK_VERSION"):
        gen.main(["--check"])


def test_a_key_in_two_pin_files_is_refused(tree: Path) -> None:
    (tree / "engines" / "zz.env").write_text("TEI_TAG=v1\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="TEI_TAG is in two pin files"):
        gen.read_pins(tree)


def test_the_router_moves_with_the_digest_or_the_hash_of_its_bytes(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    names = [gen.LLAMA_SWAP.file("v999", cell) for cell in gen.LLAMA_SWAP.suffixes]
    parsers = [gen.GGUF_PARSER.file("v9.0.0", cell) for cell in gen.GGUF_PARSER.suffixes]
    release = _release("v999", *names)
    release["assets"][0]["digest"] = None
    answers = {
        **_releases("mostlygeek/llama-swap", release, _release("v1000", draft=True)),
        names[0]: b"router bytes",
        **_releases("gpustack/gguf-parser-go", _release("v9.0.0", *parsers)),
    }
    _serve(monkeypatch, answers)
    assert bump.main(["bundled"]) == 0
    pins = gen.read_pins(tree)
    assert pins["ENGINE_LLAMA_SWAP_VERSION"] == "v999"
    assert pins["ENGINE_GGUF_PARSER_REF"] == "v9.0.0"
    for cell in gen.GGUF_PARSER.suffixes:
        key = gen.GGUF_PARSER.key(cell)
        assert (pins[f"{key}_SHA256"], pins[f"{key}_SIZE"]) == ("a" * 64, "7")
    assert pins["LLAMA_SWAP_LINUX_X86_64_SHA256"] == hashlib.sha256(b"router bytes").hexdigest()
    assert pins["LLAMA_SWAP_LINUX_ARM64_SHA256"] == "a" * 64
    assert pins["LLAMA_SWAP_WINDOWS_X86_64_SIZE"] == "7"
    assert 'bumped llama-swap: {"ENGINE_LLAMA_SWAP_VERSION": "v999"}' in capsys.readouterr().out


def test_a_release_without_a_router_file_is_held_by_name(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = gen.read_pins(tree)
    answers = {
        **_releases("mostlygeek/llama-swap", _release("v999")),
        **_releases("gpustack/gguf-parser-go"),
    }
    _serve(monkeypatch, answers)
    assert bump.main(["bundled"]) == 0
    missing = gen.LLAMA_SWAP.file("v999", "linux-x86_64")
    assert f"held llama-swap: v999 has no {missing}" in capsys.readouterr().out
    assert gen.read_pins(tree) == before


def test_a_release_without_a_parser_file_is_held_by_name(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = gen.read_pins(tree)
    answers = {
        **_releases("mostlygeek/llama-swap"),
        **_releases("gpustack/gguf-parser-go", _release("v9.0.0")),
    }
    _serve(monkeypatch, answers)
    assert bump.main(["bundled"]) == 0
    assert "held gguf-parser: v9.0.0 has no gguf-parser-linux-amd64" in capsys.readouterr().out
    assert gen.read_pins(tree) == before


def _pack_answers(pins: dict[str, str]) -> dict[str, Any]:
    """Upstream with nothing newer than the pins."""
    old = _release("v0.0.1")
    repos = (
        "ggml-org/llama.cpp",
        pins["MISTRALRS_REPO"],
        pins["TEI_REPO"],
        pins["OVMS_REPO"],
        pins["LEMONADE_REPO"],
    )
    answers: dict[str, Any] = {}
    for repo in repos:
        answers |= _releases(repo, old)
    platform = pins["MLX_PLATFORM"]
    core = f"mlx-{pins['MLX_VERSION']}-cp312-cp312-{platform}.whl"
    metal = f"mlx_metal-{pins['MLX_VERSION']}-py3-none-{platform}.whl"
    answers |= _pypi("mlx-lm", **{pins["MLX_LM_VERSION"]: [_file("x")], "9.9.9rc1": [_file("x")]})
    answers |= _pypi("mlx", **{pins["MLX_VERSION"]: [_file(core)]})
    answers |= _pypi("mlx-metal", **{pins["MLX_VERSION"]: [_file(metal)]})
    answers |= _pypi("openvino", **{pins["OPENVINO_VERSION"]: [_file("x")]})
    answers[f"{_API}/{pins['IK_LLAMA_REPO']}/commits/main"] = {"sha": pins["IK_LLAMA_COMMIT"]}
    return answers


def test_packs_with_nothing_newer_change_no_file(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = {path: path.read_bytes() for path in gen.pin_files(tree)}
    monkeypatch.setenv("GH_TOKEN", "secret")
    seen = _serve(monkeypatch, _pack_answers(gen.read_pins(tree)))
    assert bump.main(["packs"]) == 0
    assert capsys.readouterr().out == ""
    assert {path: path.read_bytes() for path in before} == before
    with_token = {call["url"].split("/")[2] for call in seen if "Authorization" in call}
    assert with_token == {"api.github.com"}


def test_each_pack_moves_to_its_newest_release(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pins = gen.read_pins(tree)
    platform = pins["MLX_PLATFORM"]
    ovms = _release(
        "v2031.1.0",
        "ovms_ubuntu22_2031.1.0_python_off.tar.gz",
        "ovms_windows_2031.1.0_python_off.zip",
    )
    lemonade = _release(
        "v2032.1.0",
        "lemonade-embeddable-2032.1.0-ubuntu-x64.tar.gz",
        "lemonade-embeddable-2032.1.0-windows-x64.zip",
    )
    lemonade_repo, ovms_repo = pins["LEMONADE_REPO"], pins["OVMS_REPO"]
    wheel = "openvino-2099.1.0-1-cp312-cp312-manylinux_2_28_x86_64.whl"
    core = f"mlx-0.99.0-cp312-cp312-{platform}.whl"
    metal = f"mlx_metal-0.99.0-py3-none-{platform}.whl"
    answers = _pack_answers(pins)
    answers |= _releases("ggml-org/llama.cpp", _release("b99999", prerelease=True))
    answers |= _releases(
        pins["TEI_REPO"],
        _release("v99.0.0-rc1"),
        _release("v98.0.0", prerelease=True),
        _release("v97.0.0"),
    )
    answers |= _releases(pins["MISTRALRS_REPO"], _release("v96.0.0"))
    answers |= _releases(ovms_repo, ovms)
    answers[f"https://raw.githubusercontent.com/{ovms_repo}/v2031.1.0/versions.mk"] = (
        "OV_GENAI_BRANCH ?= " + "c" * 40 + "\n"
    )
    answers |= _releases(lemonade_repo, lemonade)
    backends = f"{lemonade_repo}/v2032.1.0/src/cpp/resources/backend_versions.json"
    answers[f"https://raw.githubusercontent.com/{backends}"] = {"flm": {"npu": "v9.9.9"}}
    answers |= _pypi("openvino", **{"2099.1.0": [_file(wheel)]})
    answers |= _pypi("mlx-lm", **{"0.99.1": [_file("x")]})
    answers |= _pypi("mlx", **{"0.99.0": [_file(core)], "1.0.0": [_file("x")]})
    answers |= _pypi("mlx-metal", **{"0.99.0": [_file(metal)]})
    answers[f"{_API}/{pins['IK_LLAMA_REPO']}/commits/main"] = {"sha": "d" * 40}
    _serve(monkeypatch, answers)
    locked: list[str] = []

    def compile_lock(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        assert {"--no-emit-package=kernels", "--no-emit-package=tomlkit"} <= set(command)
        locked.append(Path(command[-3]).read_text(encoding="utf-8"))
        Path(command[-1]).write_text("mlx-lm==0.99.1\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(bump.subprocess, "run", compile_lock)
    assert bump.main(["packs"]) == 0
    moved = gen.read_pins(tree)
    assert moved["LLAMA_PACK_TAG"] == "b99999"
    assert moved["TEI_TAG"] == "v97.0.0"
    assert moved["MISTRALRS_TAG"] == "v96.0.0"
    assert moved["IK_LLAMA_COMMIT"] == "d" * 40
    assert (moved["OVMS_VERSION"], moved["OVMS_GENAI_COMMIT"]) == ("2031.1.0", "c" * 40)
    assert moved["OVMS_WINDOWS_ARCHIVE"] == "ovms_windows_2031.1.0_python_off.zip"
    assert (moved["LEMONADE_TAG"], moved["LEMONADE_FLM_TAG"]) == ("v2032.1.0", "v9.9.9")
    assert moved["OPENVINO_WHEEL_URL"] == f"https://files.example/{wheel}"
    assert (moved["MLX_LM_VERSION"], moved["MLX_VERSION"]) == ("0.99.1", "0.99.0")
    lock = (tree / moved["MLX_REQUIREMENTS"]).read_text(encoding="utf-8")
    assert lock.startswith("# The whole tree of the mlx pack")
    assert lock.endswith("mlx-lm==0.99.1\n")
    assert locked == [
        f"mlx-lm==0.99.1\nmlx @ https://files.example/{core}\n"
        f"mlx-metal @ https://files.example/{metal}\n"
    ]
    assert f"held mlx-lm: mlx 1.0.0 has no files for {platform}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("answers", "held"),
    [
        ("openvino", "held OpenVINO: 2099.1.0 has no cp312 manylinux_2_28 wheel"),
        ("genai", "held OpenVINO Model Server: versions.mk of v2031.1.0 names no"),
        ("no-mlx", "held mlx-lm: no mlx release has files for"),
        (
            "lock",
            "held mlx-lm: mlx-lm 9.0.0 does not resolve with these mlx files: no solution "
            + "because " * 60
            + "end\n",
        ),
    ],
)
def test_an_engine_that_cannot_move_whole_is_held_by_name(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answers: str,
    held: str,
) -> None:
    pins = gen.read_pins(tree)
    served = _pack_answers(pins)
    if answers == "openvino":
        served |= _pypi("openvino", **{"2099.1.0": [_file("x")]})
    if answers == "genai":
        stem = "2031.1.0_python_off"
        served |= _releases(
            pins["OVMS_REPO"],
            _release("v2031.1.0", f"ovms_ubuntu22_{stem}.tar.gz", f"ovms_windows_{stem}.zip"),
        )
        repo = pins["OVMS_REPO"]
        served[f"https://raw.githubusercontent.com/{repo}/v2031.1.0/versions.mk"] = "none\n"
    if answers == "no-mlx":
        served |= _pypi("mlx", **{"9.0.0": [_file("x", yanked=True)], "8.0.0": [_file("x")]})
    if answers == "lock":
        served |= _pypi("mlx-lm", **{"9.0.0": [_file("x")]})
        stderr = "no solution\n  " + "because " * 60 + "end\n"
        failed = subprocess.CompletedProcess([], 1, "", stderr)
        monkeypatch.setattr(bump.subprocess, "run", lambda *_, **__: failed)
    _serve(monkeypatch, served)
    before = gen.read_pins(tree)
    assert bump.main(["packs"]) == 0
    assert held in capsys.readouterr().out
    assert gen.read_pins(tree) == before


def test_a_yanked_release_is_not_taken(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = gen.read_pins(tree)
    yanked = _file("openvino-2099.1.0-1-cp312-cp312-manylinux_2_28_x86_64.whl", yanked=True)
    answers = _pack_answers(before)
    answers |= _pypi("openvino", **{before["OPENVINO_VERSION"]: [_file("x")], "2099.1.0": [yanked]})
    _serve(monkeypatch, answers)
    assert bump.main(["packs"]) == 0
    assert capsys.readouterr().out == ""
    assert gen.read_pins(tree) == before


def test_a_failed_request_writes_nothing(tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pins = gen.read_pins(tree)
    answers = _pack_answers(pins)
    answers |= _releases(pins["TEI_REPO"], _release("v97.0.0"))
    answers |= _releases(pins["LEMONADE_REPO"])
    answers[f"{_API}/{pins['LEMONADE_REPO']}/releases?per_page=100"] = 500
    _serve(monkeypatch, answers)
    with pytest.raises(httpx.HTTPStatusError, match="500"):
        bump.main(["packs"])
    assert gen.read_pins(tree) == pins


def test_an_unknown_group_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        bump.main(["other"])
    assert "invalid" in capsys.readouterr().err


_PINNED_PACKS = [
    "llama.cpp-1.5.1-1.cpu.tar.gz",
    "ik_llama.cpp-0+gitaaaaaaaaaaaa-1.cpu.tar.gz",
    "mistral.rs-2.0.0-1.cpu.tar.gz",
    "tei-3.0.0-1.cpu.tar.gz",
    "mlx-4.0.0-1.metal.tar.gz",
    "ovms-5.0.0-1.openvino.tar.gz",
]
# Published packs of the engine whose pinned 6.0.0 is not published.
_OTHER_VERSIONS = [
    "lemonade-5.9.0-1.npu.tar.gz",
    "lemonade-6.0.0.1-1.npu.tar.gz",
]


def test_each_pinned_version_without_a_published_wheel_is_named(
    tree: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _set(
        tree,
        LLAMA_PACK_TAG="b5",
        IK_LLAMA_COMMIT="a" * 40,
        MISTRALRS_TAG="v2.0.0",
        TEI_TAG="v3.0.0",
        MLX_LM_VERSION="4.0.0",
        OVMS_VERSION="5.0.0",
        LEMONADE_VERSION="6.0.0",
    )
    first = f"{_API}/tobocop2/lilbee-engine-packs/releases?per_page=100"
    second = first + "&page=2"
    pages = {first: _PINNED_PACKS[:3], second: [*_PINNED_PACKS[3:], *_OTHER_VERSIONS]}
    seen: list[dict[str, str]] = []

    def get(url: str, *, headers: dict[str, str], **_: object) -> httpx.Response:
        seen.append(headers)
        published = {"draft": False, "assets": [{"name": name} for name in pages[url]]}
        draft = {"draft": True, "assets": [{"name": "lemonade-6.0.0-1-linux-x86_64-npu.tar.gz"}]}
        links = {"Link": f'<{second}>; rel="next"'} if url == first else {}
        request = httpx.Request("GET", url)
        return httpx.Response(200, json=[published, draft], headers=links, request=request)

    monkeypatch.setattr(unpublished.httpx, "get", get)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert unpublished.main() == 0
    assert capsys.readouterr().out == "Lemonade: 6.0.0\n"
    assert "Authorization" not in seen[0]
    monkeypatch.setenv("GH_TOKEN", "secret")
    assert unpublished.published_assets() == {*_PINNED_PACKS, *_OTHER_VERSIONS}
    assert seen[-1]["Authorization"] == "Bearer secret"
