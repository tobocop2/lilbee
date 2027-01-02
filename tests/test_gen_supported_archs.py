"""The readers that take each engine's architecture set from its source."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import httpx
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "gen_supported_archs.py"


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    # The tool imports its helpers from the tools folder, as a script run does.
    _load(TOOL.with_name("gen_engine_pins.py"))
    _load(TOOL.with_name("github_api.py"))
    return _load(TOOL)


_CORE = "mistralrs-core/src"
_GGUF_ROUTES = {
    f"{_CORE}/gguf/mod.rs": "pub enum GGUFArchitecture {\n    Alpha,\n}",
    f"{_CORE}/gguf/normal_registry.rs": (
        "impl FromStr for CanonicalGgufArchitecture {\n"
        ' match v { "beta-moe" => Ok(a),\n _ => Err(e), } }'
    ),
    f"{_CORE}/gguf/multimodal_vision_registry.rs": (
        'require_architecture(architecture, "gamma", "proj")?;\n'
        "fn require_architecture(architecture: &str, expected: &str) {}"
    ),
    f"{_CORE}/gguf/qwen4exp.rs": 'pub(crate) const ARCHITECTURE: &str = "delta";',
    f"{_CORE}/pipeline/gguf.rs": (
        'if architecture.eq_ignore_ascii_case("epsilon") {}\n'
        "match architecture.as_str() {\n"
        ' "zeta" => (a),\n "eta" | "theta" => (b),\n'
        ' architecture => { bail!("not this one") } }'
    ),
}


def _loader(*arms: str) -> str:
    body = "\n".join(arms)
    return f"fn from_causal_lm_name(name: &str) {{ match name {{\n{body}\nother => bail!() }} }}"


def test_a_pin_is_read_from_its_pin_file(tool: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "engine.env"
    path.write_text(
        "# REF=comment\nREPO=https://github.com/owner/name.git\nREF=v1\n", encoding="utf-8"
    )
    assert tool.pin(path, "REPO", "REF") == ("owner/name", "v1")
    with pytest.raises(SystemExit, match="OTHER not found"):
        tool.pin(path, "OTHER")


def test_mistral_reads_every_name_of_a_match_arm(tool: ModuleType) -> None:
    folder = "mistralrs-core/src/pipeline/loaders"
    source = tool.Source(
        {
            f"{folder}/normal_loaders.rs": _loader('"OneModel" => Ok(a),'),
            f"{folder}/multimodal_loaders.rs": _loader(
                '"FirstModel" | "SecondModel" => Ok(b),',
                '"ThirdModel"\n| "FourthModel"\n=> Ok(c),',
            ),
            f"{folder}/embedding_loaders.rs": _loader('"EmbedModel" => Ok(d),'),
            **_GGUF_ROUTES,
        }
    )
    sets = tool.mistral_sets(source)
    vision = {"FirstModel", "SecondModel", "ThirdModel", "FourthModel"}
    assert sets["MISTRALRS_VISION_CLASSES"] == vision
    assert sets["MISTRALRS_CHAT_CLASSES"] == vision | {"OneModel"}


def _mistral_source(tool: ModuleType, routes: dict[str, str]) -> object:
    folder = "mistralrs-core/src/pipeline/loaders"
    loaders = ("normal_loaders", "multimodal_loaders", "embedding_loaders")
    files = {f"{folder}/{name}.rs": _loader('"OneModel" => Ok(a),') for name in loaders}
    return tool.Source(files | routes)


def test_mistral_reads_the_gguf_names_of_every_load_route(tool: ModuleType) -> None:
    sets = tool.mistral_sets(_mistral_source(tool, _GGUF_ROUTES))
    # "epsilon" is the direct text loader, which refuses the window flag chat gets.
    assert sets["MISTRALRS_GGUF_ARCHS"] == {"alpha", "beta-moe", "delta"}
    assert sets["MISTRALRS_GGUF_VISION_ARCHS"] == {"gamma", "zeta", "eta", "theta"}


@pytest.mark.parametrize("route", sorted(_GGUF_ROUTES))
def test_a_gguf_route_that_names_nothing_stops_the_generator(tool: ModuleType, route: str) -> None:
    emptied = {
        "mod.rs": "pub enum GGUFArchitecture {\n}",
        "normal_registry.rs": "impl FromStr for CanonicalGgufArchitecture { _ => Err(e) }",
        "multimodal_vision_registry.rs": "",
        "qwen4exp.rs": "",
        "gguf.rs": "match architecture.as_str() { architecture => {} }",
    }[route.rpartition("/")[2]]
    with pytest.raises(SystemExit, match="no architecture name"):
        tool.mistral_sets(_mistral_source(tool, _GGUF_ROUTES | {route: emptied}))


def test_mlx_reads_a_module_that_imports_its_model(tool: ModuleType) -> None:
    source = tool.Source(
        {
            "mlx_lm/models/own.py": "class Model: pass\nclass ModelArgs: pass\n",
            "mlx_lm/models/borrows.py": "from .own import Model\nclass ModelArgs: pass\n",
            "mlx_lm/models/helper.py": "from .own import ModelArgs\n",
            "mlx_lm/utils.py": 'MODEL_REMAPPING = {"alias": "own"}\n',
        }
    )
    assert tool.mlx_model_types(source) == {"own", "borrows", "alias"}


def test_a_projector_converter_keeps_the_text_architecture(tool: ModuleType) -> None:
    constants = 'MODEL_ARCH_NAMES = {MODEL_ARCH.QWEN2VL: "qwen2vl", MODEL_ARCH.MMPROJ: "clip"}\n'
    conversion = """
@ModelBase.register("SomeForConditionalGeneration")
class Text(ModelBase):
    model_arch = gguf.MODEL_ARCH.QWEN2VL

@ModelBase.register("SomeForConditionalGeneration")
class Projector(ModelBase):
    model_arch = gguf.MODEL_ARCH.MMPROJ
"""
    source = tool.Source({"gguf-py/gguf/constants.py": constants, "conversion/some.py": conversion})
    assert tool.converter_map(source) == {"SomeForConditionalGeneration": "qwen2vl"}


def _answers(tool: ModuleType, monkeypatch: pytest.MonkeyPatch, link: str) -> list[str]:
    asked: list[str] = []

    def get(url: str, **_kwargs: object) -> httpx.Response:
        asked.append(url)
        request = httpx.Request("GET", url)
        if "/compare/" in url:
            body = {"merge_base_commit": {"sha": "abc123"}}
            return httpx.Response(200, json=body, request=request)
        headers = {"Link": link} if link else {}
        return httpx.Response(200, json=[], headers=headers, request=request)

    monkeypatch.setattr(tool.httpx, "get", get)
    return asked


def test_the_base_build_counts_the_commits_of_the_merge_base(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = '<https://api.github.com/x?sha=abc123&per_page=1&page=13614>; rel="last"'
    asked = _answers(tool, monkeypatch, link)
    assert tool.base_build("owner/llama.cpp", "memory-20000101-000000", "def456") == "b13614"
    assert asked[0].endswith("/compare/master...owner:llama.cpp:def456")
    assert "sha=abc123" in asked[1]


def test_an_upstream_tag_is_its_own_base_build(tool: ModuleType) -> None:
    assert tool.base_build("ggml-org/llama.cpp", "b9665", "def456") == "b9665"


def test_a_history_that_cannot_be_counted_stops_the_generator(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answers(tool, monkeypatch, "")
    with pytest.raises(SystemExit, match="cannot count"):
        tool.base_build("owner/llama.cpp", "memory-20000101-000000", "def456")


@pytest.mark.parametrize(("token", "sent"), [("secret", "Bearer secret"), ("", None)])
def test_each_api_request_carries_the_token_of_the_environment(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch, token: str, sent: str | None
) -> None:
    seen: dict[str, str | None] = {}

    def get(url: str, *, headers: dict[str, str], **_kwargs: object) -> httpx.Response:
        seen[url] = headers.get("Authorization")
        request = httpx.Request("GET", url)
        if "/compare/" in url:
            body = {"merge_base_commit": {"sha": "abc123"}}
            return httpx.Response(200, json=body, request=request)
        if "/commits/" in url:
            return httpx.Response(200, json={"sha": "def456"}, request=request)
        link = '<https://api.github.com/x?page=7>; rel="last"'
        return httpx.Response(200, json=[], headers={"Link": link}, request=request)

    monkeypatch.setattr(tool.httpx, "get", get)
    monkeypatch.setenv("GH_TOKEN", token)
    commit = tool.pinned_commit("owner/llama.cpp", "memory-20000101-000000")
    tool.base_build("owner/llama.cpp", "memory-20000101-000000", commit)
    assert len(seen) == 3
    assert set(seen.values()) == {sent}


def test_the_source_archive_request_carries_no_token(
    tool: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, str]] = []

    def get(url: str, *, headers: dict[str, str], **_kwargs: object) -> httpx.Response:
        seen.append(headers)
        return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr(tool.httpx, "get", get)
    monkeypatch.setenv("GH_TOKEN", "secret")
    with pytest.raises(httpx.HTTPStatusError):
        tool.fetch("owner/repo", "v1")
    assert len(seen) == 1
    assert "Authorization" not in seen[0]
