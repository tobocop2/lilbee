"""The host gate and the catalog filter that hides rows this host cannot run."""

from __future__ import annotations

import re

import pytest

from conftest import stub_hf_listing
from lilbee.app.services import get_services
from lilbee.catalog import query as _query
from lilbee.catalog import runnable
from lilbee.catalog.formatting import enrich_catalog
from lilbee.catalog.models import CatalogModel, CatalogResult
from lilbee.catalog.query import get_catalog, resolve_pull_target
from lilbee.catalog.runnable import (
    EngineOffer,
    EngineState,
    HiddenReason,
    explain,
    hidden_summary,
    runnable_formats,
)
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.host_gate import HostGate, gate_on
from lilbee.providers.fleet.host_caps import Feature, HostCaps, NvidiaGpu
from tests.conformance.fake_adapter import FakeAdapter

PRESENT = Feature(True)
ABSENT = Feature(False, "The host lacks it.")
UNKNOWN = Feature(False, "could not be read", known=False)


def _host(
    *,
    avx2: Feature = PRESENT,
    neon: Feature = PRESENT,
    gpus: tuple[NvidiaGpu, ...] = (),
    known: bool = True,
) -> HostCaps:
    return HostCaps(
        os=None,
        arch=None,
        avx2=avx2,
        neon=neon,
        gpus=gpus,
        nvidia_driver_cuda=None,
        nvidia_reason="" if known else host_caps.NVIDIA_UNREADABLE,
        nvidia_known=known,
    )


GPU = (NvidiaGpu("GTX", (6, 1)),)


@pytest.mark.parametrize(
    ("feature", "ok", "known", "auto"),
    [
        (PRESENT, True, True, True),
        (ABSENT, False, True, False),
        (UNKNOWN, True, False, False),
    ],
    ids=["present", "absent", "unknown"],
)
def test_gate_on_each_feature_state(feature: Feature, ok: bool, known: bool, auto: bool) -> None:
    gate = gate_on(feature)
    assert (gate.ok, gate.known, gate.auto_selectable) == (ok, known, auto)
    assert gate.reason == feature.reason


@pytest.mark.parametrize("field", ["avx2", "neon"])
@pytest.mark.parametrize(
    ("feature", "ok", "auto"),
    [(PRESENT, True, True), (ABSENT, False, False), (UNKNOWN, True, False)],
    ids=["known-present", "known-absent", "unknown"],
)
def test_host_field_gates_in_three_states(
    field: str, feature: Feature, ok: bool, auto: bool
) -> None:
    host = _host(**{field: feature})
    gate = gate_on(getattr(host, field))
    assert (gate.ok, gate.auto_selectable) == (ok, auto)


@pytest.mark.parametrize(
    ("gpus", "known", "ok", "auto"),
    [(GPU, True, True, True), ((), True, False, False), ((), False, True, False)],
    ids=["known-present", "known-absent", "unknown"],
)
def test_nvidia_field_gates_in_three_states(
    gpus: tuple[NvidiaGpu, ...], known: bool, ok: bool, auto: bool
) -> None:
    gate = gate_on(Feature(bool(gpus), "no NVIDIA GPU", known=known))
    assert (gate.ok, gate.auto_selectable) == (ok, auto)
    if not ok or not known:
        assert gate.reason


def test_absent_wins_over_unknown_and_unknown_shows_its_reason() -> None:
    assert gate_on(UNKNOWN, ABSENT) == HostGate(False, "The host lacks it.")
    assert gate_on(PRESENT, UNKNOWN) == HostGate(True, "could not be read", known=False)


def test_llama_runs_on_any_host() -> None:
    assert LLAMA.host_gate(_host(avx2=ABSENT, neon=ABSENT)).auto_selectable


def _fake_offer(state: EngineState = EngineState.INSTALLED) -> EngineOffer:
    return EngineOffer(FakeAdapter(), state)


def test_unknown_field_keeps_the_model_visible_and_says_why() -> None:
    host = _host(avx2=UNKNOWN, gpus=GPU)
    offers = [_fake_offer()]
    assert explain({ModelFormat.SAFETENSORS}, host, offers) is None
    assert offers[0].adapter.host_gate(host).reason == "could not be read"


def test_refused_host_hides_with_the_gate_reason() -> None:
    hidden = explain({ModelFormat.SAFETENSORS}, _host(avx2=ABSENT, gpus=GPU), [_fake_offer()])
    assert hidden is not None
    assert hidden.reason is HiddenReason.HOST_UNSUPPORTED
    assert hidden.text.startswith("This computer cannot run it. ")
    assert hidden.text == "This computer cannot run it. The host lacks it."
    assert not re.search(r"\. [a-z]", hidden.text)


class _StrictFake(FakeAdapter):
    """A second engine for the same format that refuses the host for its own reason."""

    name = "strict-fake"

    def host_gate(self, host: HostCaps) -> HostGate:
        return HostGate(False, "The host lacks a second thing.")


def test_every_engine_refusal_reason_shows_once_in_order() -> None:
    offers = [_fake_offer(), EngineOffer(_StrictFake(), EngineState.INSTALLED), _fake_offer()]
    hidden = explain({ModelFormat.SAFETENSORS}, _host(avx2=ABSENT, gpus=GPU), offers)
    assert hidden is not None
    assert hidden.text == (
        "This computer cannot run it. The host lacks it. The host lacks a second thing."
    )


def _llama_only_offers() -> list[EngineOffer]:
    return [EngineOffer(LLAMA, EngineState.INSTALLED)]


def test_no_engine_for_the_format_hides_it() -> None:
    hidden = explain({ModelFormat.MLX}, _host(), _llama_only_offers())
    assert hidden is not None
    assert hidden.reason is HiddenReason.NO_ENGINE
    assert "mlx" in hidden.text


def test_unavailable_engine_does_not_count() -> None:
    offers = [_fake_offer(EngineState.UNAVAILABLE)]
    hidden = explain({ModelFormat.SAFETENSORS}, _host(gpus=GPU), offers)
    assert hidden is not None
    assert hidden.reason is HiddenReason.NO_ENGINE


def test_runnable_formats_drops_what_no_engine_runs() -> None:
    both = {ModelFormat.GGUF, ModelFormat.MLX}
    assert runnable_formats(both, _host(), _llama_only_offers()) == {ModelFormat.GGUF}


def test_summary_counts_and_dedupes_reasons() -> None:
    assert hidden_summary([]) == ""
    assert hidden_summary(["no engine for mlx", "no engine for mlx"]) == (
        "2 hidden (no engine for mlx)"
    )


def _row(repo: str, formats: frozenset[ModelFormat]) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        formats=formats,
    )


def test_catalog_hides_a_row_and_lists_one_row_with_runnable_formats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_query, "default_offers", _llama_only_offers)
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {
            "text-generation": [
                _row("a/both", frozenset({ModelFormat.GGUF, ModelFormat.MLX})),
                _row("b/mlx-only", frozenset({ModelFormat.MLX})),
            ]
        },
    )
    result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    assert [(m.hf_repo, m.formats) for m in result.models] == [("a/both", {ModelFormat.GGUF})]
    assert [(h.hf_repo, h.reason) for h in result.hidden] == [("b/mlx-only", "no_engine")]


def test_every_surface_shows_the_same_hidden_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_query, "default_offers", _llama_only_offers)
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch, {"text-generation": [_row("b/mlx-only", frozenset({ModelFormat.MLX}))]}
    )
    result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    texts = [h.text for h in result.hidden]
    assert texts == ["no engine for mlx"]
    assert hidden_summary(texts) == "1 hidden (no engine for mlx)"
    assert enrich_catalog(result, set()) == []


@pytest.mark.asyncio
async def test_server_and_mcp_lists_carry_the_same_hidden_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_query, "default_offers", _llama_only_offers)
    from lilbee import mcp_server
    from lilbee.server import handlers

    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {
            "text-generation": [
                _row("a/both", frozenset({ModelFormat.GGUF, ModelFormat.MLX})),
                _row("b/mlx-only", frozenset({ModelFormat.MLX})),
            ]
        },
    )
    resp = await handlers.models_catalog(task="chat", source="native")
    assert [h.text for h in resp.hidden] == ["no engine for mlx"]
    assert resp.hidden_summary == "1 hidden (no engine for mlx)"
    assert [(m.hf_repo, m.formats) for m in resp.models] == [("a/both", ["gguf"])]
    listed = mcp_server.catalog_browse(task="chat")
    assert listed["hidden_summary"] == resp.hidden_summary


def _two_format_offers() -> list[EngineOffer]:
    return [EngineOffer(LLAMA, EngineState.INSTALLED), _fake_offer()]


def _by_format_listing(
    monkeypatch: pytest.MonkeyPatch, rows: dict[ModelFormat, list[CatalogModel]]
) -> list[ModelFormat]:
    """Serve one stream per weight format, as the Hub filter does; record the formats asked."""
    from lilbee.app.services import get_services
    from lilbee.catalog.models import HfPage

    asked: list[ModelFormat] = []

    def _fetch(**kwargs: object) -> HfPage:
        fmt = ModelFormat(str(kwargs["fmt"]))
        asked.append(fmt)
        return HfPage(models=rows.get(fmt, []), next_cursor=None)

    monkeypatch.setattr(get_services().hf_client, "fetch_models", _fetch)
    return asked


def test_scan_reads_one_stream_per_engine_format_and_merges_by_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    monkeypatch.setattr(_query, "default_offers", _two_format_offers)
    monkeypatch.setattr(runnable, "session_host", lambda: _host(gpus=GPU))
    gguf = _row("a/gguf", frozenset({ModelFormat.GGUF}))
    st = _row("b/st", frozenset({ModelFormat.SAFETENSORS}))
    both_a = _row("c/both", frozenset({ModelFormat.GGUF}))
    both_b = _row("c/both", frozenset({ModelFormat.SAFETENSORS, ModelFormat.GGUF}))
    asked = _by_format_listing(
        monkeypatch,
        {ModelFormat.GGUF: [gguf, both_a], ModelFormat.SAFETENSORS: [st, both_b]},
    )
    result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    assert sorted(asked) == [ModelFormat.GGUF, ModelFormat.SAFETENSORS]
    assert sorted(m.hf_repo for m in result.models) == ["a/gguf", "b/st", "c/both"]
    assert result.hidden == ()


def test_a_hidden_pick_the_scan_finds_again_counts_once(monkeypatch: pytest.MonkeyPatch) -> None:
    pick = _row("p/mlx-pick", frozenset({ModelFormat.MLX}))
    monkeypatch.setattr(_query, "get_picks", lambda **_: [pick])
    stub_hf_listing(
        monkeypatch, {"text-generation": [pick, _row("a/ok", frozenset({ModelFormat.GGUF}))]}
    )
    result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    assert [h.hf_repo for h in result.hidden] == ["p/mlx-pick"]


def test_hidden_rows_follow_the_search_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_query, "get_picks", lambda **_: [])
    stub_hf_listing(
        monkeypatch,
        {
            "text-generation": [
                _row("b/mlx-llama", frozenset({ModelFormat.MLX})),
                _row("c/mlx-qwen", frozenset({ModelFormat.MLX})),
            ]
        },
    )
    result = get_catalog(task=ModelTask.CHAT, search="qwen", hf_client=get_services().hf_client)
    assert [h.hf_repo for h in result.hidden] == ["c/mlx-qwen"]


def test_a_failing_host_read_leaves_the_catalog_open_and_says_why(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from lilbee.catalog import runnable

    def _refuse() -> HostCaps:
        raise OSError("uname refused")

    monkeypatch.setattr(runnable, "detect", _refuse)
    runnable._read_host.cache_clear()
    try:
        monkeypatch.setattr(_query, "get_picks", lambda **_: [])
        stub_hf_listing(
            monkeypatch, {"text-generation": [_row("a/ok", frozenset({ModelFormat.GGUF}))]}
        )
        with caplog.at_level("WARNING", logger="lilbee.catalog.runnable"):
            result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
        host = runnable.session_host()
    finally:
        runnable._read_host.cache_clear()
    assert [m.hf_repo for m in result.models] == ["a/ok"]
    assert "uname refused" in caplog.text
    assert (host.avx2.known, host.nvidia_known) == (False, False)
    assert host.nvidia_reason == host_caps.NVIDIA_UNREADABLE


def test_a_host_read_that_raises_something_else_leaves_the_catalog_open(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from lilbee.catalog import runnable

    def _bug() -> HostCaps:
        raise KeyError("nvml table missing")

    monkeypatch.setattr(runnable, "detect", _bug)
    runnable._read_host.cache_clear()
    try:
        monkeypatch.setattr(_query, "get_picks", lambda **_: [])
        stub_hf_listing(
            monkeypatch, {"text-generation": [_row("a/ok", frozenset({ModelFormat.GGUF}))]}
        )
        with caplog.at_level("WARNING", logger="lilbee.catalog.runnable"):
            result = get_catalog(task=ModelTask.CHAT, hf_client=get_services().hf_client)
    finally:
        runnable._read_host.cache_clear()
    assert [m.hf_repo for m in result.models] == ["a/ok"]
    assert "nvml table missing" in caplog.text


def test_a_failed_host_read_is_read_again_on_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lilbee.catalog import runnable

    real = host_caps.collect(system="Linux", machine="x86_64", cpu_info={}, nvidia=None)
    answers: list[HostCaps | OSError] = [OSError("uname refused"), real]

    def _detect() -> HostCaps:
        answer = answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        return answer

    monkeypatch.setattr(runnable, "detect", _detect)
    runnable._read_host.cache_clear()
    try:
        first = runnable.session_host()
        second = runnable.session_host()
        third = runnable.session_host()
    finally:
        runnable._read_host.cache_clear()
    assert first is not real
    assert second is real
    assert third is real
    assert answers == []


def _format_row(repo: str, fmt: ModelFormat) -> CatalogModel:
    return CatalogModel(
        hf_repo=repo,
        gguf_filename="*.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=ModelTask.CHAT,
        format=fmt,
        formats=frozenset({fmt}),
    )


def test_a_gguf_install_does_not_mark_the_same_repos_mlx_row_installed() -> None:
    result = CatalogResult(
        total=2,
        limit=20,
        offset=0,
        models=[_format_row("a/dual", ModelFormat.GGUF), _format_row("a/dual", ModelFormat.MLX)],
    )
    enriched = enrich_catalog(result, {"a/dual/model-Q4_K_M.gguf"})
    assert [(e.hf_repo, e.installed) for e in enriched] == [("a/dual", True), ("a/dual", False)]
    both = enrich_catalog(result, {"a/dual/model-Q4_K_M.gguf", "a/dual#mlx"})
    assert [e.installed for e in both] == [True, True]


def test_installed_keys_read_each_ref_by_repo_and_format() -> None:
    from lilbee.catalog.refs import installed_keys

    keys = installed_keys(["a/b/m.gguf", "a/b#mlx", "a/b", "a/b#bogus"])
    assert keys == {
        ("a/b", ModelFormat.GGUF),
        ("a/b", ModelFormat.MLX),
        ("a/b#bogus", ModelFormat.GGUF),
    }


def test_the_installed_filter_keys_a_row_by_repo_and_format() -> None:
    class Manager:
        def list_installed(self) -> list[str]:
            return ["a/dual/model-Q4_K_M.gguf"]

    gguf_row = _format_row("a/dual", ModelFormat.GGUF)
    mlx_row = _format_row("a/dual", ModelFormat.MLX)
    installed = _query._installed_filter(True, Manager())
    missing = _query._installed_filter(False, Manager())
    assert installed is not None and missing is not None
    assert (installed(gguf_row), installed(mlx_row)) == (True, False)
    assert (missing(gguf_row), missing(mlx_row)) == (False, True)


def test_ref_with_a_format_resolves_to_an_entry_of_that_format() -> None:
    from lilbee.catalog.query import resolve_pull_target

    entry = resolve_pull_target("acme/two#openvino", hf_client=get_services().hf_client)
    assert entry is not None
    assert (entry.hf_repo, entry.format, entry.pull_ref) == (
        "acme/two",
        ModelFormat.OPENVINO,
        "acme/two#openvino",
    )
    assert resolve_pull_target("acme/two#nonsense", hf_client=get_services().hf_client) is None
    assert resolve_pull_target("two#mlx", hf_client=get_services().hf_client) is None
    assert resolve_pull_target("ac me/two#mlx", hf_client=get_services().hf_client) is None


@pytest.mark.parametrize(
    ("ref", "repo", "filename", "task"),
    [
        ("acme/Repo-GGUF#gguf", "acme/Repo-GGUF", "*.gguf", ModelTask.CHAT),
        ("acme/Repo-GGUF", "acme/Repo-GGUF", "*.gguf", ModelTask.CHAT),
        ("acme/Repo-GGUF/m-Q4_K_M.gguf#gguf", "acme/Repo-GGUF", "m-Q4_K_M.gguf", ModelTask.CHAT),
        ("acme/Repo-GGUF/m-Q4_K_M.gguf", "acme/Repo-GGUF", "m-Q4_K_M.gguf", ModelTask.CHAT),
        ("BAAI/bge-reranker-GGUF#gguf", "BAAI/bge-reranker-GGUF", "*.gguf", ModelTask.RERANK),
        ("acme/embed-GGUF/e.gguf#gguf", "acme/embed-GGUF", "e.gguf", ModelTask.EMBEDDING),
    ],
)
def test_the_gguf_qualifier_resolves_like_no_qualifier(
    ref: str, repo: str, filename: str, task: ModelTask
) -> None:
    entry = resolve_pull_target(ref, hf_client=get_services().hf_client)
    assert entry is not None
    assert (entry.hf_repo, entry.gguf_filename, entry.task, entry.format, entry.featured) == (
        repo,
        filename,
        task,
        ModelFormat.GGUF,
        False,
    )


@pytest.mark.parametrize(
    "ref", ["two#gguf", "ac me/two#gguf", "owner/repo/../escape/m.gguf#gguf", "acme/Repo#GGUF"]
)
def test_the_gguf_qualifier_on_a_bad_ref_has_no_target(ref: str) -> None:
    assert resolve_pull_target(ref, hf_client=get_services().hf_client) is None


def _mac() -> HostCaps:
    return host_caps.collect(
        system="Darwin", machine="arm64", cpu_info={}, nvidia=None, mac_ver="14.5"
    )


def _linux() -> HostCaps:
    return host_caps.collect(
        system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=None
    )


def _llama_and_mlx(state: EngineState) -> list[EngineOffer]:
    return [EngineOffer(LLAMA, EngineState.INSTALLED), EngineOffer(ADAPTERS[EngineName.MLX], state)]


@pytest.mark.parametrize(
    ("state", "host", "expected"),
    [
        (EngineState.INSTALLED, _mac(), [ModelFormat.GGUF, ModelFormat.MLX]),
        (EngineState.INSTALLED, _linux(), [ModelFormat.GGUF]),
        (EngineState.INSTALLABLE, _mac(), [ModelFormat.GGUF, ModelFormat.MLX]),
        (EngineState.UNAVAILABLE, _mac(), [ModelFormat.GGUF]),
    ],
    ids=["installed-on-mac", "installed-on-linux", "installable-on-mac", "unavailable-on-mac"],
)
def test_the_hub_scan_asks_for_the_formats_of_the_engines_that_run_here(
    state: EngineState, host: HostCaps, expected: list[ModelFormat]
) -> None:
    assert _query._scan_formats(_llama_and_mlx(state), host, ModelTask.CHAT) == expected
