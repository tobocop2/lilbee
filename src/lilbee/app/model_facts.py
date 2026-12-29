"""The facts of a model that the details window, the tool, the API and the CLI all show."""

from __future__ import annotations

from fnmatch import fnmatch
from typing import TYPE_CHECKING

from pydantic import BaseModel

from lilbee.app import engine_service
from lilbee.app.engine_choice import engine_for_ref
from lilbee.app.model_description import hub_repo
from lilbee.catalog.card_text import clean_line, clean_value
from lilbee.catalog.formatting import clean_display_name, derive_param_count, extract_quant
from lilbee.catalog.hf_client import hub_page_url
from lilbee.catalog.refs import canonical_ref, parse_model_ref
from lilbee.catalog.types import ModelTask
from lilbee.core.client_text import TwoSided, recorded, rewritten
from lilbee.core.config import cfg
from lilbee.modelhub.registry import ModelRegistry
from lilbee.providers.fleet.engines.choice import AUTO, NoEngineError
from lilbee.providers.model_ref import routes_to_native_model

if TYPE_CHECKING:
    from lilbee.catalog import CatalogModel
    from lilbee.modelhub.model_manager import RemoteModel

_BYTES_PER_GIB = 1024**3
# A file name with this is a pattern over the repo's files, not a file.
_PATTERN_MARK = "*"


class ModelFacts(BaseModel):
    """What is known about one model; an unknown fact is empty."""

    ref: str
    name: str
    summary: str = ""
    task: ModelTask | None = None
    parameters: str = ""
    quantization: str = ""
    size_gb: float | None = None
    size_estimated: bool = True
    min_ram_gb: float | None = None
    downloads: int | None = None
    installed: bool | None = False
    """None when the server or provider that holds the model cannot be asked."""
    file: str = ""
    link: str = ""
    engine: engine_service.EngineOption | None = None
    other_engines: list[engine_service.EngineOption] = []
    engine_problem: TwoSided = ""


def model_facts(
    ref: str,
    *,
    known: CatalogModel | None = None,
    remote: RemoteModel | None = None,
    installed_elsewhere: bool | None = False,
) -> ModelFacts:
    """The facts of *ref* from the listing row and the server row a caller holds.

    Reads the registry and the engines, never the network. *installed_elsewhere* says
    whether another program holds the model, which the registry cannot see, or None
    when that program cannot be asked.
    """
    registry = ModelRegistry(cfg.models_dir)
    ref = registry.installed_ref(canonical_ref(ref))
    repo = None if remote is not None else hub_repo(ref)
    manifest = next((m for m in registry.list_installed() if m.ref == ref), None)
    facts = ModelFacts(
        ref=ref,
        name=ref,
        installed=manifest is not None or remote is not None or installed_elsewhere,
        link=hub_page_url(repo) if repo else "",
    )
    if known is not None:
        _fill_from_listing(facts, known)
    elif remote is not None:
        facts.name = remote.name
        facts.task = ModelTask(remote.task) if remote.task else None
        facts.parameters = remote.parameter_size
    elif repo:
        facts.name = clean_display_name(repo)
    if repo:
        named = parse_model_ref(ref).filename
        _fill_file(facts, named, known)
        if known is not None and named and not fnmatch(named, known.gguf_filename):
            # The listing row sizes another file of the repo.
            facts.size_gb = facts.min_ram_gb = None
    if manifest is not None:
        size = manifest.total_size_bytes or manifest.size_bytes
        facts.size_gb = round(size / _BYTES_PER_GIB, 1)
        facts.size_estimated = False
        facts.task = facts.task or manifest.task
        _fill_file(facts, manifest.gguf_filename, known)
    # A server model runs in that server, so no engine here loads it.
    if remote is None and (repo or routes_to_native_model(ref, read_presets=True)):
        _fill_engines(facts)
    _clean_values(facts)
    return facts


def _clean_values(facts: ModelFacts) -> None:
    """Clean each label and message; the ref, file and link stay as a program needs them."""
    facts.name = clean_value(facts.name)
    facts.parameters = clean_value(facts.parameters)
    facts.quantization = clean_value(facts.quantization)
    facts.engine_problem = rewritten(facts.engine_problem, clean_value)


def _fill_from_listing(facts: ModelFacts, known: CatalogModel) -> None:
    facts.name = known.display_name
    facts.summary = clean_line(known.description)
    facts.task = known.task
    facts.parameters = derive_param_count(known)
    facts.size_gb = known.size_gb if known.size_gb > 0 else None
    facts.min_ram_gb = known.min_ram_gb or None
    facts.downloads = known.downloads if known.downloads > 0 else None


def _fill_file(facts: ModelFacts, filename: str, known: CatalogModel | None) -> None:
    """Set the file and its quantization from *filename*, else from the listing row."""
    name = filename or (known.gguf_filename if known is not None else "")
    facts.quantization = extract_quant(name)
    is_file = _PATTERN_MARK not in name and (known is None or name != known.hf_repo)
    facts.file = name if is_file else ""


def _fill_engines(facts: ModelFacts) -> None:
    """The engine a run would use now, then the others that load the model."""
    try:
        current = engine_for_ref(facts.ref, cfg).name
    except NoEngineError as exc:
        facts.engine_problem = recorded(exc)
        return
    for option in engine_service.engine_options(facts.ref):
        if option.name == current:
            facts.engine = option
        elif option.name != AUTO:
            facts.other_engines.append(option)
