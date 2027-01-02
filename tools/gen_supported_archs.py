#!/usr/bin/env python3
"""Regenerate ``lilbee/_generated/engine_archs.py`` from the pinned engine sources.

Each engine loads a set of architectures that its own source declares. This tool reads
that set from the source at the ref that ``engine-versions.env`` or ``engines/*.env``
pins, writes one module with every set and its ref, and writes the README table.
The sources are read as text; nothing of them is imported or run.

Run after an engine pin moves (``make engine-archs``). ``tests/test_engine_archs.py``
fails when the generated module is left behind.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tarfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx
from jinja2 import Template

from gen_engine_pins import read_pin_file
from github_api import github_headers

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ENGINE_ENV = _REPO_ROOT / "engine-versions.env"
_ENGINES_DIR = _REPO_ROOT / "engines"
_MLX_REQUIREMENTS = _REPO_ROOT / "packaging" / "engine-mlx" / "requirements.txt"
_OUT = _REPO_ROOT / "src" / "lilbee" / "_generated" / "engine_archs.py"
_README = _REPO_ROOT / "README.md"
_README_START = "<!-- supported-archs:start -->"
_README_END = "<!-- supported-archs:end -->"
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
_TEMPLATE = "engine_archs.py.jinja"
_TRANSFORMERS_REPO = "huggingface/transformers"
_UPSTREAM_LLAMA = "ggml-org/llama.cpp"

# { LLM_ARCH_LLAMA, "llama" } entries of llama.cpp's LLM_ARCH_NAMES table.
_ARCH_ENTRY_RE = re.compile(r'\{\s*LLM_ARCH_[A-Z0-9_]+\s*,\s*"([^"]+)"\s*\}')
# LLM_ARCH_UNKNOWN's name. A sentinel for "not recognised", never a loadable model.
_UNKNOWN_ARCH = "(unknown)"
_MISTRAL_CORE = "mistralrs-core/src"
_MISTRAL_LOADERS = f"{_MISTRAL_CORE}/pipeline/loaders"
_TEI_BACKEND = "backends/candle/src/lib.rs"
_GENAI_TABLES = "site/docs/supported-models/_components"
_SERDE_NAME_RE = re.compile(r'#\[serde\((?:rename\(deserialize = |rename = |alias = )"([^"]+)"')
_TEI_GPU_ONLY_RE = re.compile(r"\(Config::(\w+)\(_\), Device::Cpu \| Device::Metal\(_\)\) => Err")

Sets = Mapping[str, frozenset[str]]


@dataclass(frozen=True)
class Source:
    """The files of one repository at one ref, by path from the repository root."""

    files: Mapping[str, str]

    def read(self, path: str) -> str:
        try:
            return self.files[path]
        except KeyError:
            raise SystemExit(f"the pinned source holds no {path}") from None

    def under(self, folder: str) -> dict[str, str]:
        """The Python files directly inside *folder*, by path."""
        parent = PurePosixPath(folder)
        return {
            path: text
            for path, text in sorted(self.files.items())
            if PurePosixPath(path).parent == parent and path.endswith(".py")
        }


def fetch(repo: str, ref: str) -> Source:
    """The text files of *repo* at *ref*, from GitHub's source archive."""
    response = httpx.get(
        f"https://codeload.github.com/{repo}/tar.gz/{ref}",
        headers={"User-Agent": "lilbee"},
        follow_redirects=True,
        timeout=300.0,
    )
    response.raise_for_status()
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith((".py", ".rs", ".cpp", ".ts")):
                handle = archive.extractfile(member)
                if handle is not None:
                    name = member.name.partition("/")[2]
                    files[name] = handle.read().decode("utf-8", "replace")
    return Source(files)


def _github(path: str) -> httpx.Response:
    """A successful GitHub API response for *path* under ``/repos``."""
    response = httpx.get(
        f"https://api.github.com/repos/{path}",
        headers={"Accept": "application/vnd.github+json", **github_headers()},
        follow_redirects=True,
        timeout=30.0,
    )
    response.raise_for_status()
    return response


def pinned_commit(repo: str, ref: str) -> str:
    """The commit *ref* resolves to in *repo*, through any annotated tag."""
    return str(_github(f"{repo}/commits/{ref}").json()["sha"])


def base_build(repo: str, ref: str, commit: str) -> str:
    """The upstream build ``b<N>`` that the llama.cpp *ref* of *repo* is based on.

    Upstream numbers a build by the commits it holds, so N counts the commits of the
    merge base with upstream master.
    """
    if re.fullmatch(r"b\d+", ref):
        return ref
    owner, _, name = repo.partition("/")
    compare = _github(f"{_UPSTREAM_LLAMA}/compare/master...{owner}:{name}:{commit}")
    merge_base = str(compare.json()["merge_base_commit"]["sha"])
    history = _github(f"{_UPSTREAM_LLAMA}/commits?sha={merge_base}&per_page=1")
    last = history.links.get("last")
    if last is None:
        raise SystemExit(f"cannot count the commits of {merge_base}")
    return f"b{httpx.URL(last['url']).params['page']}"


def pin(path: Path, *keys: str) -> tuple[str, ...]:
    """The values of *keys* in the pin file *path*; a repository URL reads as ``owner/name``."""
    values = read_pin_file(path)
    missing = [key for key in keys if key not in values]
    if missing:
        raise SystemExit(f"{missing[0]} not found in {path}")
    return tuple(
        values[key].removeprefix("https://github.com/").removesuffix(".git") for key in keys
    )


def transformers_version(requirements: Path) -> str:
    found = re.search(r"^transformers==(\S+)", requirements.read_text(encoding="utf-8"), re.M)
    if found is None:
        raise SystemExit(f"no transformers pin in {requirements}")
    return found.group(1)


def arch_table(source: Source) -> frozenset[str]:
    """Every ``general.architecture`` string that llama.cpp's arch table maps."""
    names = set(_ARCH_ENTRY_RE.findall(source.read("src/llama-arch.cpp")))
    return frozenset(names - {_UNKNOWN_ARCH})


# One match arm: a quoted name, or several joined with ``|``.
_MATCH_ARM_RE = re.compile(r'((?:"[A-Za-z0-9_.]+"\s*\|\s*)*"[A-Za-z0-9_.]+")\s*=>')


def _causal_names(source: Source, loader: str) -> frozenset[str]:
    text = source.read(f"{_MISTRAL_LOADERS}/{loader}.rs")
    start = text.index("fn from_causal_lm_name")
    body = text[start : text.index("other =>", start)]
    arms = _MATCH_ARM_RE.findall(body)
    return frozenset(name for arm in arms for name in re.findall(r'"([^"]+)"', arm))


def _between(text: str, start: str, end: str) -> str:
    begin = text.index(start) + len(start)
    return text[begin : text.index(end, begin)]


def _route_names(routes: Mapping[str, list[str]]) -> frozenset[str]:
    """The names of all *routes*; a route that parses to nothing stops the generator."""
    for route, names in routes.items():
        if not names:
            raise SystemExit(f"no architecture name parsed from {route} of mistral.rs")
    return frozenset(name for names in routes.values() for name in names)


def _mistral_text_names(source: Source) -> frozenset[str]:
    """Every ``general.architecture`` string that mistral.rs loads from a GGUF file alone.

    The direct gemma3 text loader is left out: it refuses the window flag chat always gets.
    """
    enum = source.read(f"{_MISTRAL_CORE}/gguf/mod.rs")
    registry = source.read(f"{_MISTRAL_CORE}/gguf/normal_registry.rs")
    qwen4 = source.read(f"{_MISTRAL_CORE}/gguf/qwen4exp.rs")
    body = _between(enum[enum.index("pub enum GGUFArchitecture") :], "{", "}")
    from_str = _between(registry, "impl FromStr for CanonicalGgufArchitecture", "_ =>")
    return _route_names(
        {
            "the loader enum": [v.lower() for v in re.findall(r"^\s*(\w+),", body, re.M)],
            "the text registry": re.findall(r'"([^"]+)"\s*=>', from_str),
            "the qwen4exp loader": re.findall(r'const ARCHITECTURE: &str = "([^"]+)"', qwen4),
        }
    )


def _mistral_projector_names(source: Source) -> frozenset[str]:
    """Every ``general.architecture`` string that mistral.rs loads with a projector."""
    projectors = source.read(f"{_MISTRAL_CORE}/gguf/multimodal_vision_registry.rs")
    pipeline = source.read(f"{_MISTRAL_CORE}/pipeline/gguf.rs")
    arms = _between(pipeline, "match architecture.as_str() {", "architecture => {")
    return _route_names(
        {
            "the projector pairs": re.findall(
                r'require_architecture\(architecture, "([^"]+)"', projectors
            ),
            "the multimodal loader": re.findall(r'"([^"]+)"', arms),
        }
    )


def mistral_sets(source: Source) -> dict[str, frozenset[str]]:
    """The classes of each mistral.rs loader table and the GGUF names it reads."""
    vision = _causal_names(source, "multimodal_loaders")
    return {
        "MISTRALRS_GGUF_ARCHS": _mistral_text_names(source),
        "MISTRALRS_GGUF_VISION_ARCHS": _mistral_projector_names(source),
        "MISTRALRS_CHAT_CLASSES": _causal_names(source, "normal_loaders") | vision,
        "MISTRALRS_VISION_CLASSES": vision,
        "MISTRALRS_EMBED_CLASSES": _causal_names(source, "embedding_loaders"),
    }


def _tei_variants(body: str) -> dict[str, list[str]]:
    """Each variant of the ``Config`` enum with the ``model_type`` values it reads."""
    variants: dict[str, list[str]] = {}
    renames: list[str] = []
    aliases: list[str] = []
    for line in (raw.strip() for raw in body.splitlines()[1:]):
        attribute = _SERDE_NAME_RE.match(line)
        if attribute:
            (aliases if "alias" in line else renames).append(attribute.group(1))
            continue
        variant = re.match(r"([A-Za-z0-9]+)\(", line)
        if variant:
            kebab = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", variant.group(1)).lower()
            variants[variant.group(1)] = [*(renames or [kebab]), *aliases]
            renames, aliases = [], []
    return variants


def tei_sets(source: Source) -> dict[str, frozenset[str]]:
    """The ``model_type`` values of TEI's candle backend on CUDA and on CPU or Metal."""
    text = source.read(_TEI_BACKEND)
    start = text.index("enum Config {")
    variants = _tei_variants(text[start : text.index("\n}", start)])
    gpu_only = set(_TEI_GPU_ONLY_RE.findall(text))
    return {
        "TEI_CUDA_MODEL_TYPES": frozenset(v for names in variants.values() for v in names),
        "TEI_CPU_METAL_MODEL_TYPES": frozenset(
            v for variant, names in variants.items() if variant not in gpu_only for v in names
        ),
    }


def _binds(text: str) -> set[str]:
    """The names a module defines as classes or imports at the top level."""
    names: set[str] = set()
    for node in ast.parse(text).body:
        if isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def mlx_model_types(source: Source) -> frozenset[str]:
    """The ``model_type`` values mlx-lm loads: its model modules and its remapping keys."""
    names = {
        PurePosixPath(path).stem
        for path, text in source.under("mlx_lm/models").items()
        if {"Model", "ModelArgs"} <= _binds(text)
    }
    for node in ast.walk(ast.parse(source.read("mlx_lm/utils.py"))):
        if isinstance(node, ast.Assign) and _target(node) == "MODEL_REMAPPING":
            names.update(ast.literal_eval(node.value))
    return frozenset(names)


def genai_classes(source: Source) -> frozenset[str]:
    """The classes that the OpenVINO GenAI documentation lists as validated."""
    found: set[str] = set()
    for table in ("llm", "vlm", "embedding", "text-rerank"):
        text = source.read(f"{_GENAI_TABLES}/{table}-models-table/models.ts")
        found.update(re.findall(r"architecture:\s*'([^']+)'", text))
    return frozenset(found)


def _target(node: ast.Assign) -> str:
    first = node.targets[0]
    return first.id if isinstance(first, ast.Name) else ""


def _model_arch_names(constants: str) -> dict[str, str]:
    """The ``MODEL_ARCH`` enum member of each GGUF architecture name."""
    for node in ast.walk(ast.parse(constants)):
        if not (isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Dict)):
            continue
        target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
        if isinstance(target, ast.Name) and target.id == "MODEL_ARCH_NAMES":
            return {
                key.attr: value.value
                for key, value in zip(node.value.keys, node.value.values, strict=True)
                if isinstance(key, ast.Attribute) and isinstance(value, ast.Constant)
            }
    raise SystemExit("MODEL_ARCH_NAMES not found in gguf-py constants")


@dataclass(frozen=True)
class _Converter:
    """One converter class: the HF names it registers, its arch and its bases."""

    registered: tuple[str, ...]
    arch: str | None
    bases: tuple[str, ...]


def _converter_class(node: ast.ClassDef) -> _Converter:
    registered = tuple(
        arg.value
        for decorator in node.decorator_list
        if isinstance(decorator, ast.Call) and _attribute(decorator.func) == "register"
        for arg in decorator.args
        if isinstance(arg, ast.Constant)
    )
    arch = next(
        (
            statement.value.attr
            for statement in node.body
            if isinstance(statement, ast.Assign)
            and _target(statement) == "model_arch"
            and isinstance(statement.value, ast.Attribute)
        ),
        None,
    )
    bases = tuple(b.id if isinstance(b, ast.Name) else _attribute(b) for b in node.bases)
    return _Converter(registered, arch, bases)


def _attribute(node: ast.expr) -> str:
    return node.attr if isinstance(node, ast.Attribute) else ""


_PROJECTOR_ARCH = "clip"


def converter_map(source: Source) -> dict[str, str]:
    """HF class name to GGUF architecture name, from llama.cpp's converter."""
    names = _model_arch_names(source.read("gguf-py/gguf/constants.py"))
    files = [*source.under("conversion").values(), source.files.get("convert_hf_to_gguf.py", "")]
    classes = {
        node.name: _converter_class(node)
        for text in files
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.ClassDef)
    }

    def arch_of(name: str) -> str | None:
        found = classes.get(name)
        if found is None:
            return None
        return found.arch or next((a for base in found.bases if (a := arch_of(base))), None)

    mapped: dict[str, str] = {}
    for name, found in classes.items():
        arch = names.get(arch_of(name) or "")
        # A vision projector converter registers the class name of its text model.
        if arch and arch != _PROJECTOR_ARCH:
            mapped.update(dict.fromkeys(found.registered, arch))
    return mapped


def auto_model_types(source: Source) -> dict[str, frozenset[str]]:
    """HF class name to the ``model_type`` values of transformers' auto mappings."""
    out: dict[str, set[str]] = {}
    for text in source.under("src/transformers/models/auto").values():
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Assign) and _target(node).endswith("_MAPPING_NAMES"):
                _add_pairs(out, node.value)
    return {name: frozenset(types) for name, types in out.items()}


_PAIR = 2


def _add_pairs(out: dict[str, set[str]], mapping: ast.expr) -> None:
    for pair in ast.walk(mapping):
        if not (isinstance(pair, ast.Tuple) and len(pair.elts) == _PAIR):
            continue
        key, value = pair.elts
        if isinstance(key, ast.Constant) and isinstance(value, ast.Constant):
            is_type = not re.search(r"(For[A-Z]|Model$)", str(key.value))
            if is_type and isinstance(value.value, str) and value.value[:1].isupper():
                out.setdefault(value.value, set()).add(str(key.value))


@dataclass(frozen=True)
class Names:
    """The joins that give one architecture one name across engines."""

    gguf: frozenset[str]
    converter: Mapping[str, str]
    model_types: Mapping[str, frozenset[str]]

    def of_class(self, name: str) -> str:
        if name in self.converter:
            return self.converter[name]
        return next(iter(sorted(self.model_types.get(name, ()))), name)

    def of_model_type(self, model_type: str) -> str:
        if model_type in self.gguf:
            return model_type
        converted = sorted(
            self.converter[name]
            for name, types in self.model_types.items()
            if model_type in types and name in self.converter
        )
        return converted[0] if converted else model_type


def readme_rows(sets: Sets, names: Names) -> dict[str, list[str]]:
    """Each architecture with the engines that list it, in the table's engine order."""
    cpu_tei = {names.of_model_type(t) for t in sets["TEI_CPU_METAL_MODEL_TYPES"]}
    mistral_classes = sets["MISTRALRS_CHAT_CLASSES"] | sets["MISTRALRS_EMBED_CLASSES"]
    columns: list[tuple[str, Iterable[str]]] = [
        ("llama.cpp", sets["LLAMA_CPP_ARCHS"]),
        ("ik_llama.cpp", sets["IK_LLAMA_ARCHS"]),
        (
            "mistral.rs",
            {
                *sets["MISTRALRS_GGUF_ARCHS"],
                *sets["MISTRALRS_GGUF_VISION_ARCHS"],
                *(names.of_class(c) for c in mistral_classes),
            },
        ),
        ("TEI", {names.of_model_type(t) for t in sets["TEI_CUDA_MODEL_TYPES"]}),
        ("MLX", {names.of_model_type(t) for t in sets["MLX_MODEL_TYPES"]}),
        ("OpenVINO Model Server", {names.of_class(c) for c in sets["OVMS_CLASSES"]}),
    ]
    rows: dict[str, list[str]] = {}
    for engine, archs in columns:
        for arch in archs:
            label = "TEI (CUDA only)" if engine == "TEI" and arch not in cpu_tei else engine
            rows.setdefault(arch, []).append(label)
    return dict(sorted(rows.items()))


def render_readme_block(rows: Mapping[str, list[str]]) -> str:
    """The README's generated supported-architectures block, markers included."""
    table = "\n".join(f"| `{arch}` | {', '.join(engines)} |" for arch, engines in rows.items())
    return (
        f"{_README_START}\n"
        "Each engine loads its own set of architectures, and the table below comes from the "
        "source of each engine at the version lilbee ships. A model is offered when an engine "
        "that runs on your computer lists its architecture. The OpenVINO backend of llama.cpp "
        "loads what llama.cpp loads. The list for OpenVINO Model Server is what OpenVINO "
        "documents as validated, not a limit.\n"
        "\n"
        "<details>\n"
        f"<summary><b>All {len(rows)} supported model architectures. "
        "Click to expand.</b></summary>\n"
        "\n"
        "| Architecture | Engines |\n"
        "|---|---|\n"
        f"{table}\n"
        "\n"
        "</details>\n"
        f"{_README_END}"
    )


def readme_with_block(readme: str, block: str) -> str:
    """*readme* with the generated block replacing whatever sits between the markers."""
    start = readme.index(_README_START)
    end = readme.index(_README_END) + len(_README_END)
    return readme[:start] + block + readme[end:]


def render(refs: Mapping[str, str], sets: Sets) -> str:
    """The generated module, laid out as ``ruff format`` leaves it.

    A Python module rather than a data file on purpose: lilbee's standalone builds
    register package data one ``--include-data-files`` line at a time, so a JSON or
    TOML list would have to be added to every packaging path and would fail at
    runtime in whichever one got missed. A module needs no registration anywhere.
    """
    template = Template(
        (_TEMPLATE_DIR / _TEMPLATE).read_text(),
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    return template.render(refs=refs, sets={name: sorted(values) for name, values in sets.items()})


def read_engines() -> tuple[dict[str, str], Sets, Names]:
    """The refs, the sets and the name joins of every pinned engine."""
    llama_repo, llama_ref = pin(_ENGINE_ENV, "ENGINE_LLAMA_CPP_REPO", "ENGINE_LLAMA_CPP_REF")
    commit = pinned_commit(llama_repo, llama_ref)
    ik_repo, ik_ref = pin(_ENGINES_DIR / "ik.env", "IK_LLAMA_REPO", "IK_LLAMA_COMMIT")
    mistral_repo, mistral_ref = pin(
        _ENGINES_DIR / "mistralrs.env", "MISTRALRS_REPO", "MISTRALRS_TAG"
    )
    tei_repo, tei_ref = pin(_ENGINES_DIR / "tei.env", "TEI_REPO", "TEI_TAG")
    mlx_repo, mlx_version = pin(_ENGINES_DIR / "mlx.env", "MLX_LM_REPO", "MLX_LM_VERSION")
    genai_repo, genai_ref = pin(_ENGINES_DIR / "ovms.env", "OVMS_GENAI_REPO", "OVMS_GENAI_COMMIT")
    llama = fetch(llama_repo, commit)
    sets = {
        "LLAMA_CPP_ARCHS": arch_table(llama),
        "IK_LLAMA_ARCHS": arch_table(fetch(ik_repo, ik_ref)),
        **mistral_sets(fetch(mistral_repo, mistral_ref)),
        **tei_sets(fetch(tei_repo, tei_ref)),
        "MLX_MODEL_TYPES": mlx_model_types(fetch(mlx_repo, f"v{mlx_version}")),
        "OVMS_CLASSES": genai_classes(fetch(genai_repo, genai_ref)),
    }
    empty = sorted(name for name, values in sets.items() if not values)
    if empty:
        raise SystemExit(f"nothing parsed for {', '.join(empty)}")
    transformers = fetch(_TRANSFORMERS_REPO, f"v{transformers_version(_MLX_REQUIREMENTS)}")
    names = Names(
        gguf=frozenset().union(
            sets["LLAMA_CPP_ARCHS"],
            sets["IK_LLAMA_ARCHS"],
            sets["MISTRALRS_GGUF_ARCHS"],
            sets["MISTRALRS_GGUF_VISION_ARCHS"],
        ),
        converter=converter_map(llama),
        model_types=auto_model_types(transformers),
    )
    refs = {
        "ENGINE_LLAMA_CPP_REF": llama_ref,
        "LLAMA_CPP_COMMIT": commit,
        "LLAMA_CPP_BASE_BUILD": base_build(llama_repo, llama_ref, commit),
        "IK_LLAMA_SOURCE_REF": ik_ref,
        "MISTRALRS_SOURCE_REF": mistral_ref,
        "TEI_SOURCE_REF": tei_ref,
        "MLX_LM_SOURCE_REF": f"v{mlx_version}",
        "OVMS_GENAI_SOURCE_REF": genai_ref,
    }
    return refs, sets, names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero if the generated file is out of date, writing nothing",
    )
    args = ap.parse_args()

    refs, sets, names = read_engines()
    rendered = render(refs, sets)
    rows = readme_rows(sets, names)
    readme_new = readme_with_block(_README.read_text(), render_readme_block(rows))

    if args.check:
        current = _OUT.read_text() if _OUT.exists() else ""
        if current != rendered or _README.read_text() != readme_new:
            print(
                f"{_OUT} or the README arch block is out of date; run: make engine-archs",
                file=sys.stderr,
            )
            return 1
        print(f"{_OUT} and the README arch block are up to date")
        return 0

    _OUT.write_text(rendered)
    _README.write_text(readme_new)
    counts = ", ".join(f"{name}={len(values)}" for name, values in sets.items())
    print(f"wrote {_OUT} and the README table ({len(rows)} architectures): {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
