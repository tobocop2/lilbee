"""Each error that lilbee raises or returns with its own words carries them to a client."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

import lilbee
from lilbee.core.client_text import UNEXPECTED_FAILURE_MESSAGE, client_words, for_client

_ROOT = Path(lilbee.__file__).parent
# The terminal prints the full text of an error.
_TERMINAL = "cli/"
_PLAIN_ERRORS = {
    "FileNotFoundError",
    "KeyError",
    "NotImplementedError",
    "PermissionError",
    "RuntimeError",
    "ValueError",
}
# A provider error reads its own mark, so its class alone gives a client no words.
_PROVIDER_ERROR = "ProviderError"
_CLIENT_CLASS = "ClientFacing"
_CLASS_MARK = "written_for_client"
# The other error classes that a single raise marks.
_ONE_MARK = {
    "ConfigReadError",
    "CrawlerBackendError",
    "ListingOfflineError",
    "MissingPackError",
    "NoPublishedPackError",
    "OfflineDownloadError",
    "PathTraversalError",
    "ProjectorListingError",
    "ToolCancelledError",
    "ToolDownloadError",
    "WikiBuildError",
    "_NoHardLinksError",
    "_PeerLoadingError",
}
# A class method builds its own class under this name.
_OWN_CLASS = "cls"
# The functions whose error text no client reads: a caller catches it, only the terminal or
# the Python library gets it, it names a mistake in lilbee's own code, it is the text of
# another library, or it is raised in the process of an engine.
_NO_CLIENT = {
    "api.py:__init__",
    "api.py:documents",
    "catalog/hf_client.py:_safetensors_counts",
    "catalog/hf_client.py:fetch_engine_models",
    "catalog/transfers.py:_repo_dir",
    "catalog/transfers.py:note_transfer",
    "catalog/xdna.py:read_checkpoint",
    "catalog/xdna.py:read_task",
    "core/provider_rules.py:installed",
    "data/extract/backends/vision_ocr.py:process_document",
    "modelhub/models.py:_added_server_chats",
    "modelhub/models.py:_refuse_a_model_with_no_engine",
    "modelhub/models.py:ensure_chat_model",
    "modelhub/models.py:pick_default_model",
    "modelhub/models.py:prompt_model_choice",
    "modelhub/models.py:validate_disk_and_pull",
    "providers/fleet/client.py:_count_route_tokens",
    "providers/fleet/client.py:_read_check",
    "providers/fleet/client.py:_ready_upstreams",
    "providers/fleet/client.py:_render_chat_prompt",
    "providers/fleet/client.py:_reply_tokens",
    "providers/fleet/client.py:count",
    "providers/fleet/count_gate.py:_time_left",
    "providers/fleet/count_gate.py:_timed",
    "providers/fleet/count_gate.py:run",
    "providers/fleet/ctx.py:_shared_by_ratio",
    "providers/fleet/engine_record.py:_floor_per_platform",
    "providers/fleet/engines/base.py:__post_init__",
    "providers/fleet/engines/lemonade_models.py:_parameters",
    "providers/fleet/engines/lemonade_models.py:_row",
    "providers/fleet/engines/lemonade_models.py:parse_models",
    "providers/fleet/guard/mlx_guard.py:validate_model_parameters",
    "providers/fleet/pci.py:__post_init__",
    "providers/fleet/pci.py:parse",
    "providers/gguf_meta.py:file_sampling_options",
    "providers/local_servers/config_urls.py:base_url_for",
    "providers/routing_provider.py:rerank",
    "providers/sdk_llm_provider.py:count_chat_prompt_tokens",
    "providers/sdk_llm_provider.py:count_tokens",
    "providers/sdk_llm_provider.py:rerank",
    "retrieval/entities/schema.py:_slugify",
    "runtime/asyncio_loop.py:_refuse_nested_run",
    "runtime/asyncio_loop.py:run",
    "runtime/sleep_hold.py:release",
    "server/chat_completions_api/translate.py:_message_from_request",
    "wiki/drafts.py:accept_draft",
    "wiki/drafts.py:reject_draft",
}


@dataclass(frozen=True)
class _Built:
    """One raise or return of a new error: its place, its class, and if it has client words."""

    module: str
    line: int
    function: str
    error: str
    worded: bool


def _name(node: ast.expr) -> str:
    return ast.unparse(node).rsplit(".", maxsplit=1)[-1]


def _has_public_message(call: ast.Call) -> bool:
    return any(
        keyword.arg == "public_message"
        and not (isinstance(keyword.value, ast.Constant) and keyword.value.value is None)
        for keyword in call.keywords
    )


def _statements(tree: ast.Module) -> Iterator[tuple[ast.AST, str]]:
    """Each node of *tree* outside an expression, with the name of the function around it."""
    pending: list[tuple[ast.AST, str]] = [(tree, "")]
    while pending:
        node, owner = pending.pop()
        yield node, owner
        inside = isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        owner = node.name if inside else owner
        children = ast.iter_child_nodes(node)
        pending += [(child, owner) for child in children if not isinstance(child, ast.expr)]


def _built_errors(module: str, tree: ast.Module) -> Iterator[_Built]:
    """Each raise and return of *tree* that builds its error on the spot."""
    for node, owner in _statements(tree):
        given = node.exc if isinstance(node, ast.Raise) else None
        given = node.value if isinstance(node, ast.Return) else given
        if not isinstance(given, ast.Call):
            continue
        marked = _name(given.func) == for_client.__name__
        built = given.args[0] if marked else given
        if isinstance(built, ast.Call) and _name(built.func) != _OWN_CLASS:
            worded = marked or _has_public_message(built)
            yield _Built(module, node.lineno, owner, _name(built.func), worded)


def _classes(trees: dict[str, ast.Module]) -> list[ast.ClassDef]:
    """Every class of *trees* except the provider error."""
    return [
        node
        for tree in trees.values()
        for node, _ in _statements(tree)
        if isinstance(node, ast.ClassDef) and node.name != _PROVIDER_ERROR
    ]


def _family(classes: list[ast.ClassDef], roots: set[str]) -> set[str]:
    """*roots* and every class below them, stopping at the provider error."""
    bases = {node.name: {_name(base) for base in node.bases} for node in classes}
    held = set(roots)
    while added := {name for name, above in bases.items() if above & held} - held:
        held |= added
    return held


def _written_for_client(classes: list[ast.ClassDef], provider_errors: set[str]) -> set[str]:
    """The provider error classes that give a client their words by themselves."""
    return {
        node.name
        for node in classes
        if node.name in provider_errors
        for inner in ast.walk(node)
        if (isinstance(inner, ast.Assign) and _name(inner.targets[0]) == _CLASS_MARK)
        or (isinstance(inner, ast.Call) and _sets_own_words(inner))
    }


def _sets_own_words(call: ast.Call) -> bool:
    """Whether *call* is a base constructor that gets words other than its caller's."""
    passed_on = any(
        keyword.arg == "public_message" and ast.unparse(keyword.value) == "public_message"
        for keyword in call.keywords
    )
    return _name(call.func) == "__init__" and _has_public_message(call) and not passed_on


def _without_words(trees: dict[str, ast.Module]) -> dict[str, list[int]]:
    """The raises that lose their words on the way to a client: lines by ``module:function``."""
    found = [one for module, tree in trees.items() for one in _built_errors(module, tree)]
    classes = _classes(trees)
    provider_errors = _family(classes, {_PROVIDER_ERROR})
    written = _written_for_client(classes, provider_errors)
    own_words = _family(classes, {_CLIENT_CLASS} | written)
    checked = _PLAIN_ERRORS | _ONE_MARK | provider_errors
    checked |= {one.error for one in found if one.worded}
    lost: dict[str, list[int]] = {}
    for one in found:
        if one.error in checked and one.error not in own_words and not one.worded:
            lost.setdefault(f"{one.module}:{one.function}", []).append(one.line)
    return lost


@pytest.fixture(scope="module")
def lost_in_source() -> dict[str, list[int]]:
    """The raises of lilbee that lose their words, read once for the tests below."""
    names = {path.relative_to(_ROOT).as_posix(): path for path in _ROOT.rglob("*.py")}
    return _without_words(
        {
            name: ast.parse(path.read_text(encoding="utf-8"))
            for name, path in sorted(names.items())
            if not name.startswith(_TERMINAL)
        }
    )


@pytest.mark.xdist_group("client_marks")
def test_each_error_with_words_of_lilbee_carries_them_to_a_client(lost_in_source) -> None:
    lost = {place: at for place, at in lost_in_source.items() if place not in _NO_CLIENT}

    assert lost == {}


@pytest.mark.xdist_group("client_marks")
def test_each_listed_function_still_raises_an_error_that_no_client_reads(lost_in_source) -> None:
    assert lost_in_source.keys() >= _NO_CLIENT


@pytest.mark.parametrize(
    "raised",
    [
        "ValueError('Pick a name.')",
        "RuntimeError(reason)",
        "errors.WrittenError('x')",
        "ProviderError('x')",
        "ProviderError('x', public_message=None)",
    ],
)
def test_the_check_finds_an_error_without_client_words(raised: str) -> None:
    marked = "def b():\n    raise for_client(WrittenError('x'))\n"
    worded = "def c():\n    raise ProviderError('x', public_message='y')\n"
    tree = ast.parse(f"def a():\n    raise {raised}\n{marked}{worded}")

    assert _without_words({"m.py": tree}) == {"m.py:a": [2]}


def test_the_check_finds_a_returned_error_without_client_words() -> None:
    tree = ast.parse("def a():\n    return ValueError('Pick a name.')\n")

    assert _without_words({"m.py": tree}) == {"m.py:a": [2]}


@pytest.mark.parametrize(
    ("body", "lost"),
    [
        ("pass", {"m.py:a": [4]}),
        ("written_for_client = True", {}),
        ("def __init__(self): super().__init__('x', public_message='y')", {}),
        (
            "def __init__(self, public_message): "
            "super().__init__('x', public_message=public_message)",
            {"m.py:a": [4]},
        ),
    ],
)
def test_the_check_reads_the_words_of_a_provider_error_class(body: str, lost: dict) -> None:
    tree = ast.parse(f"class Refused(ProviderError):\n    {body}\ndef a():\n    raise Refused()\n")

    assert _without_words({"m.py": tree}) == lost


def test_the_check_passes_a_class_that_is_written_for_a_client() -> None:
    tree = ast.parse(
        "class Refused(ClientFacing, ValueError): ...\n"
        "class NotSaved(Refused): ...\n"
        "def a():\n    raise NotSaved('x')\n"
        "def b():\n    raise for_client(NotSaved('x'))\n"
    )

    assert _without_words({"m.py": tree}) == {}


@pytest.mark.parametrize("kind", [ValueError, RuntimeError, FileNotFoundError, PermissionError])
def test_the_mark_decides_what_a_client_reads(kind: type[Exception]) -> None:
    assert client_words(kind("Pick a name.")) == UNEXPECTED_FAILURE_MESSAGE
    assert client_words(for_client(kind("Pick a name."))) == "Pick a name."
