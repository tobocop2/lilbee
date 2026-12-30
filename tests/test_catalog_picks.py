"""Tests for catalog/picks.py: tier spread, role verification, and caching."""

from __future__ import annotations

import pytest

from lilbee.app.services import get_services
from lilbee.catalog.models import CatalogModel, HfPage
from lilbee.catalog.types import CatalogSize, LoadAnswer, ModelCompat, ModelTask

pytestmark = pytest.mark.live_picks  # these drive the real resolution path


def _model(hf_repo: str, task: str, params: int) -> CatalogModel:
    return CatalogModel(
        hf_repo=hf_repo,
        gguf_filename="*Q4_K_M.gguf",
        size_gb=1.0,
        min_ram_gb=2.0,
        description="",
        featured=False,
        downloads=10,
        task=task,
        architecture="llama",
        compat=ModelCompat.SUPPORTED,
        params=params,
    )


# Trending order within each tier is the order these appear, so the first two of
# each tier are the ones that must be picked.
_ALL_ROLES = {
    "chat": None,  # filled below
    "embedding": [_model("e/gte-base-GGUF", "embedding", 100_000_000)],
    "vision": [_model("v/Qwen-VL-GGUF", "vision", 8_000_000_000)],
    "rerank": [_model("r/bge-reranker-GGUF", "rerank", 2_000_000_000)],
}

_CHAT_CANDIDATES = [
    _model("a/Small-1B-GGUF", "chat", 1_000_000_000),
    _model("a/Small-2B-GGUF", "chat", 2_000_000_000),
    _model("a/Small-3B-GGUF", "chat", 3_000_000_000),
    _model("a/Mid-8B-GGUF", "chat", 8_000_000_000),
    _model("a/Mid-13B-GGUF", "chat", 13_000_000_000),
    _model("a/Large-27B-GGUF", "chat", 27_000_000_000),
    _model("a/Large-34B-GGUF", "chat", 34_000_000_000),
    _model("a/Huge-70B-GGUF", "chat", 70_000_000_000),
    _model("a/Huge-405B-GGUF", "chat", 405_000_000_000),
]


_ALL_ROLES["chat"] = _CHAT_CANDIDATES


@pytest.fixture(autouse=True)
def _clean_picks(monkeypatch):
    from lilbee.catalog import picks as picks_mod

    # Drive the retry deadline to zero so a re-resolve is observable without
    # waiting out the production backoff.
    monkeypatch.setattr(picks_mod, "_RETRY_BACKOFF_S", 0.0)
    picks_mod.reset_picks()
    yield
    picks_mod.reset_picks()


def _stub_fetch(monkeypatch, by_task: dict[str, list[CatalogModel]]) -> list[dict]:
    """Route hf_client.fetch_models to *by_task*; return the recorded call log."""
    from lilbee.app.services import get_services
    from lilbee.catalog.query import pipeline_to_task

    calls: list[dict] = []

    def fake(**kw):
        calls.append(kw)
        task = pipeline_to_task(kw.get("pipeline_tag", ""))
        return HfPage(models=list(by_task.get(task, [])))

    monkeypatch.setattr(get_services().hf_client, "fetch_models", fake)
    return calls


class TestChatTierSpread:
    def test_picks_two_from_every_parameter_tier(self, monkeypatch) -> None:
        from lilbee.catalog.picks import picks_for
        from lilbee.catalog.query import size_bucket

        _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})
        chat = picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)

        assert len(chat) == 8
        by_tier = [size_bucket(m.params) for m in chat]
        for tier in CatalogSize:
            assert by_tier.count(tier) == 2

    def test_takes_the_most_popular_of_each_tier(self, monkeypatch) -> None:
        """Candidates keep trending order, so each tier contributes its head."""
        from lilbee.catalog.picks import picks_for

        _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})
        repos = [m.hf_repo for m in picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)]

        assert repos[:2] == ["a/Small-1B-GGUF", "a/Small-2B-GGUF"]
        assert "a/Small-3B-GGUF" not in repos  # third in its tier, so it loses

    def test_sparse_tier_contributes_what_it_has(self, monkeypatch) -> None:
        """A tier short of its quota does not borrow from another tier."""
        from lilbee.catalog.picks import picks_for
        from lilbee.catalog.query import size_bucket

        thin = [m for m in _CHAT_CANDIDATES if size_bucket(m.params) != CatalogSize.HUGE]
        thin.append(_model("a/Only-70B-GGUF", "chat", 70_000_000_000))
        _stub_fetch(monkeypatch, {"chat": thin})
        chat = picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)

        huge = [m for m in chat if size_bucket(m.params) == CatalogSize.HUGE]
        assert len(huge) == 1
        assert len(chat) == 7

    def test_models_without_a_parameter_count_are_skipped(self, monkeypatch) -> None:
        """A repo publishing no GGUF metadata has no tier to sit in."""
        from lilbee.catalog.picks import picks_for

        _stub_fetch(monkeypatch, {"chat": [_model("a/No-Meta-GGUF", "chat", 0)]})
        assert picks_for(ModelTask.CHAT, hf_client=get_services().hf_client) == ()


class TestEngineAnswers:
    def test_a_pick_without_an_answer_goes_behind_the_others_until_a_reset(
        self, monkeypatch
    ) -> None:
        from lilbee.catalog.picks import picks_for, record_load_answer, reset_picks

        _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})

        def small() -> list[str]:
            picks = picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)
            return [m.hf_repo for m in picks][:2]

        assert small() == ["a/Small-1B-GGUF", "a/Small-2B-GGUF"]
        record_load_answer("a/Small-1B-GGUF", LoadAnswer.NO_ANSWER)
        assert small() == ["a/Small-2B-GGUF", "a/Small-1B-GGUF"]
        record_load_answer("a/Small-1B-GGUF", LoadAnswer.REFUSED)
        assert small() == ["a/Small-2B-GGUF", "a/Small-3B-GGUF"]
        reset_picks()
        assert small() == ["a/Small-1B-GGUF", "a/Small-2B-GGUF"]


class TestRoleVerification:
    def test_drops_a_chat_model_mistagged_as_a_reranker(self, monkeypatch) -> None:
        """Regression: a live fetch returned a Llama-2 chat model under
        ``text-classification``, which would have been shown as a reranker."""
        from lilbee.catalog.picks import picks_for

        _stub_fetch(
            monkeypatch,
            {
                "rerank": [
                    _model("TheBloke/llama-2-13B-Guanaco-GGUF", "rerank", 13_000_000_000),
                    _model("pervll/bge-reranker-v2-GGUF", "rerank", 2_500_000_000),
                ]
            },
        )
        rerank = picks_for(ModelTask.RERANK, hf_client=get_services().hf_client)

        assert [m.hf_repo for m in rerank] == ["pervll/bge-reranker-v2-GGUF"]

    def test_drops_a_chat_model_mistagged_as_an_embedder(self, monkeypatch) -> None:
        from lilbee.catalog.picks import picks_for

        _stub_fetch(
            monkeypatch,
            {
                "embedding": [
                    _model("Anbeeld/Qwen3-35B-A3B-GGUF", "embedding", 35_000_000_000),
                    _model("zenyr/mxbai-embed-large-GGUF", "embedding", 300_000_000),
                    _model("x/Octen-Embedding-4B-GGUF", "embedding", 4_000_000_000),
                    _model("y/gte-base-GGUF", "embedding", 100_000_000),
                ]
            },
        )
        repos = [
            m.hf_repo for m in picks_for(ModelTask.EMBEDDING, hf_client=get_services().hf_client)
        ]

        assert "Anbeeld/Qwen3-35B-A3B-GGUF" not in repos
        assert len(repos) == 3

    def test_an_unsupported_architecture_is_never_picked(self, monkeypatch) -> None:
        """A pick is a recommendation: offering one the engine cannot load
        turns a single click into a failed download."""
        from dataclasses import replace

        from lilbee.catalog.picks import picks_for

        runnable = _model("ok/bge-reranker-GGUF", "rerank", 2_000_000_000)
        broken = replace(
            _model("no/bge-reranker-exotic-GGUF", "rerank", 2_000_000_000),
            architecture="no-such-arch",
            compat=ModelCompat.UNSUPPORTED,
        )
        _stub_fetch(monkeypatch, {"rerank": [broken, runnable]})

        assert [
            m.hf_repo for m in picks_for(ModelTask.RERANK, hf_client=get_services().hf_client)
        ] == ["ok/bge-reranker-GGUF"]

    def test_a_safety_stripped_model_is_never_picked(self, monkeypatch) -> None:
        """A pick is a recommendation: a stripped model must not be offered."""
        from dataclasses import replace

        from lilbee.catalog.picks import picks_for

        clean = _model("ok/Qwen3-8B-GGUF", "chat", 8_000_000_000)
        stripped = replace(
            _model("x/Qwen3-8B-Uncensored-GGUF", "chat", 8_000_000_000),
            safety_stripped=True,
        )
        _stub_fetch(monkeypatch, {"chat": [stripped, clean]})

        assert [
            m.hf_repo for m in picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)
        ] == ["ok/Qwen3-8B-GGUF"]

    def test_a_safety_stripped_model_is_picked_when_the_opt_in_is_on(self, monkeypatch) -> None:
        """The opt-in restores stripped models to the picks they were cut from."""
        from dataclasses import replace

        from lilbee.catalog.picks import picks_for
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "include_uncensored", True)
        clean = _model("ok/Qwen3-8B-GGUF", "chat", 8_000_000_000)
        stripped = replace(
            _model("x/Qwen3-8B-Uncensored-GGUF", "chat", 8_000_000_000),
            safety_stripped=True,
        )
        _stub_fetch(monkeypatch, {"chat": [stripped, clean]})

        assert [
            m.hf_repo for m in picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)
        ] == [
            "x/Qwen3-8B-Uncensored-GGUF",
            "ok/Qwen3-8B-GGUF",
        ]

    def test_vision_is_settled_by_the_projector_probe(self, monkeypatch) -> None:
        """An mmproj sibling is definitive, and catches VL repos no name matches.

        Neither candidate matches a vision name pattern, so only the projector
        probe can tell them apart.
        """
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import picks_for

        _stub_fetch(
            monkeypatch,
            {
                "vision": [
                    _model("a/Plain-Chat-GGUF", "vision", 7_000_000_000),
                    _model("a/Qwen3-VL-GGUF", "vision", 8_000_000_000),
                ]
            },
        )
        probed: list[str] = []

        def fake_probe(hf_repo: str) -> bool:
            probed.append(hf_repo)
            return hf_repo == "a/Qwen3-VL-GGUF"

        monkeypatch.setattr(picks_mod, "repo_has_mmproj", fake_probe)

        assert [
            m.hf_repo for m in picks_for(ModelTask.VISION, hf_client=get_services().hf_client)
        ] == ["a/Qwen3-VL-GGUF"]
        assert probed == ["a/Plain-Chat-GGUF", "a/Qwen3-VL-GGUF"]

    def test_vision_probe_stops_once_the_quota_is_met(self, monkeypatch) -> None:
        """The probe costs one request per candidate, so it must not scan on."""
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import picks_for

        quota = picks_mod._PICKS_PER_ROLE
        scanned = quota + picks_mod._SPARES
        _stub_fetch(
            monkeypatch,
            {
                "vision": [
                    _model(f"a/VL-{i}-GGUF", "vision", 8_000_000_000) for i in range(quota + 5)
                ]
            },
        )
        probed: list[str] = []
        monkeypatch.setattr(picks_mod, "repo_has_mmproj", lambda r: (probed.append(r), True)[1])

        assert len(picks_for(ModelTask.VISION, hf_client=get_services().hf_client)) == quota
        assert len(probed) == scanned  # the quota and its spares, not the rest


class TestUnreadableProjector:
    """A failed projector read must not leave a repo out of the picks for the process."""

    def _hub(self, monkeypatch, outcomes: dict[str, list[object]]) -> list[str]:
        """Patch the Hub client; each repo takes its next outcome (an exception is raised)."""
        from types import SimpleNamespace

        calls: list[str] = []

        class _Api:
            def __init__(self, token: object = None) -> None:
                pass

            def model_info(self, repo: str, timeout: float | None = None) -> object:
                calls.append(repo)
                outcome = outcomes[repo].pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return SimpleNamespace(siblings=[SimpleNamespace(rfilename=outcome)])

        monkeypatch.setattr("huggingface_hub.HfApi", _Api)
        return calls

    def test_a_repo_whose_read_failed_returns_once_the_hub_recovers(self, monkeypatch) -> None:
        from lilbee.catalog import hf_client
        from lilbee.catalog.picks import picks_for

        vision = [
            _model("v/First-VL-GGUF", "vision", 8_000_000_000),
            _model("v/Second-VL-GGUF", "vision", 8_000_000_000),
        ]
        _stub_fetch(monkeypatch, dict(_ALL_ROLES, vision=vision))
        calls = self._hub(
            monkeypatch,
            {
                "v/First-VL-GGUF": [OSError("timed out"), "mmproj-f16.gguf"],
                "v/Second-VL-GGUF": ["mmproj-f16.gguf"],
            },
        )
        hf_client.repo_has_mmproj.cache_clear()
        try:
            client = get_services().hf_client
            first = [m.hf_repo for m in picks_for(ModelTask.VISION, hf_client=client)]
            second = [m.hf_repo for m in picks_for(ModelTask.VISION, hf_client=client)]
            settled = len(calls)
            third = [m.hf_repo for m in picks_for(ModelTask.VISION, hf_client=client)]
        finally:
            hf_client.repo_has_mmproj.cache_clear()

        assert first == ["v/Second-VL-GGUF"]
        assert second == ["v/First-VL-GGUF", "v/Second-VL-GGUF"]
        assert third == second
        assert len(calls) == settled  # a fully read set is final

    def test_a_programming_error_in_the_projector_read_propagates(self, monkeypatch) -> None:
        from lilbee.catalog import hf_client
        from lilbee.catalog.picks import _has_projector, _ProjectorReads

        self._hub(monkeypatch, {"v/First-VL-GGUF": [TypeError("no timeout keyword")]})
        reads = _ProjectorReads(answers={})
        hf_client.repo_has_mmproj.cache_clear()
        try:
            with pytest.raises(TypeError, match="no timeout keyword"):
                _has_projector("v/First-VL-GGUF", reads)
        finally:
            hf_client.repo_has_mmproj.cache_clear()
        assert reads.unreadable == []

    def test_a_retry_asks_the_hub_again_only_for_the_repos_that_failed(self, monkeypatch) -> None:
        """One repo that never reads must not make every retry rescan the whole window."""
        import itertools
        from types import SimpleNamespace

        from lilbee.catalog import hf_client
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import picks_for

        window = picks_mod._UNTIERED_WINDOW
        assert window > 64  # the probe cache holds 64 keys, so it cannot carry the scan
        vision = [_model(f"v/VL-{i}-GGUF", "vision", 8_000_000_000) for i in range(window)]
        bad = "v/VL-50-GGUF"
        with_projector = {m.hf_repo for m in vision[:5]}
        _stub_fetch(monkeypatch, dict(_ALL_ROLES, vision=vision))
        calls: list[str] = []

        class _Api:
            def __init__(self, token: object = None) -> None:
                pass

            def model_info(self, repo: str, timeout: float | None = None) -> object:
                calls.append(repo)
                if repo == bad:
                    raise OSError("never reads")
                name = "mmproj-f16.gguf" if repo in with_projector else "model.gguf"
                return SimpleNamespace(siblings=[SimpleNamespace(rfilename=name)])

        monkeypatch.setattr("huggingface_hub.HfApi", _Api)
        monkeypatch.setattr(picks_mod, "_RETRY_BACKOFF_S", 30.0)
        clock = itertools.count(0, 5)  # a reader every 5 s for 300 s
        now = {"t": 0.0}
        monkeypatch.setattr(picks_mod.time, "monotonic", lambda: now["t"])
        hf_client.repo_has_mmproj.cache_clear()
        try:
            client = get_services().hf_client
            for _ in range(61):
                now["t"] = float(next(clock))
                picks_for(ModelTask.VISION, hf_client=client)
        finally:
            hf_client.repo_has_mmproj.cache_clear()

        retries = calls.count(bad)
        assert retries >= 10  # the retries ran, so the count below says something
        assert all(calls.count(m.hf_repo) == 1 for m in vision if m.hf_repo != bad)
        assert len(calls) == window + retries - 1

    def test_a_defect_in_the_role_check_is_not_a_failed_read(self, monkeypatch) -> None:
        """Only a Hub read error counts as an unreadable repo; any other error raises."""
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import _fetch_trending, _ProjectorReads

        _stub_fetch(monkeypatch, {"vision": [_model("v/VL-GGUF", "vision", 8_000_000_000)]})

        def broken(_repo: str) -> bool:
            raise RuntimeError("a defect, not a Hub error")

        monkeypatch.setattr(picks_mod, "repo_has_mmproj", broken)
        with pytest.raises(RuntimeError, match="a defect"):
            _fetch_trending(
                ModelTask.VISION,
                100,
                hf_client=get_services().hf_client,
                reads=_ProjectorReads({}),
            )


class TestPickFlagAndCaching:
    def test_picks_are_flagged_for_the_picks_section(self, monkeypatch) -> None:
        """fetch_models builds plain browse rows; the flag is what stars them."""
        from lilbee.catalog.picks import get_picks

        _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})
        assert all(m.featured for m in get_picks(hf_client=get_services().hf_client))

    def test_resolved_once_per_process(self, monkeypatch) -> None:
        """Rows must not reshuffle while the user types in the catalog search."""
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import get_picks

        monkeypatch.setattr(picks_mod, "repo_has_mmproj", lambda r: True)
        calls = _stub_fetch(monkeypatch, _ALL_ROLES)
        first = get_picks(hf_client=get_services().hf_client)
        after_first = len(calls)
        second = get_picks(hf_client=get_services().hf_client)

        assert first == second
        assert len(calls) == after_first  # no refetch

    def test_an_empty_result_is_not_memoized(self, monkeypatch) -> None:
        """An offline launch that later regains network still fills in."""
        from lilbee.catalog.picks import get_picks

        _stub_fetch(monkeypatch, {})
        assert get_picks(hf_client=get_services().hf_client) == ()

        _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})
        assert get_picks(hf_client=get_services().hf_client) != ()

    def test_a_role_missing_from_the_result_is_retried(self, monkeypatch) -> None:
        """One role's failed fetch must not leave it empty for the process."""
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import get_picks, picks_for

        monkeypatch.setattr(picks_mod, "repo_has_mmproj", lambda r: True)
        partial = dict(_ALL_ROLES, embedding=[])
        _stub_fetch(monkeypatch, partial)
        assert get_picks(hf_client=get_services().hf_client)  # served despite the gap
        assert picks_for(ModelTask.EMBEDDING, hf_client=get_services().hf_client) == ()

        _stub_fetch(monkeypatch, _ALL_ROLES)
        assert picks_for(
            ModelTask.EMBEDDING, hf_client=get_services().hf_client
        )  # refilled once HF recovered

    def test_a_complete_result_is_not_re_resolved(self, monkeypatch) -> None:
        """A full set is final; only a gap earns a retry."""
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import get_picks

        monkeypatch.setattr(picks_mod, "repo_has_mmproj", lambda r: True)
        calls = _stub_fetch(monkeypatch, _ALL_ROLES)
        get_picks(hf_client=get_services().hf_client)
        settled = len(calls)
        get_picks(hf_client=get_services().hf_client)
        get_picks(hf_client=get_services().hf_client)
        assert len(calls) == settled

    def test_a_fetch_failure_yields_no_picks_and_a_warning(self, monkeypatch, caplog) -> None:
        from lilbee.app.services import get_services
        from lilbee.catalog.picks import get_picks

        def boom(**kw):
            raise OSError("HuggingFace unreachable")

        monkeypatch.setattr(get_services().hf_client, "fetch_models", boom)
        with caplog.at_level("WARNING", logger="lilbee.catalog.picks"):
            assert get_picks(hf_client=get_services().hf_client) == ()
        [record] = [r for r in caplog.records if r.name == "lilbee.catalog.picks"]
        assert record.levelname == "WARNING"
        assert record.getMessage() == "Could not fetch model picks from HuggingFace"
        assert record.exc_info is not None
        assert record.exc_info[0] is OSError

    def test_a_programming_error_in_the_fetch_reaches_the_caller(self, monkeypatch) -> None:
        from lilbee.app.services import get_services
        from lilbee.catalog.picks import picks_for

        def broken(**kw):
            raise TypeError("fetch_models() got an unexpected keyword")

        monkeypatch.setattr(get_services().hf_client, "fetch_models", broken)
        with pytest.raises(TypeError, match="unexpected keyword"):
            picks_for(ModelTask.CHAT, hf_client=get_services().hf_client)

    def test_reset_clears_the_projector_answers_it_kept(self, monkeypatch) -> None:
        from types import SimpleNamespace

        from lilbee.catalog import hf_client
        from lilbee.catalog import picks as picks_mod

        _stub_fetch(monkeypatch, _ALL_ROLES)
        asked: list[str] = []

        class _Api:
            def __init__(self, token: object = None) -> None:
                pass

            def model_info(self, repo: str, timeout: float | None = None) -> object:
                asked.append(repo)
                return SimpleNamespace(siblings=[SimpleNamespace(rfilename="mmproj-f16.gguf")])

        monkeypatch.setattr("huggingface_hub.HfApi", _Api)
        hf_client.repo_has_mmproj.cache_clear()
        picks = picks_mod.ModelPicks()
        client = get_services().hf_client
        try:
            first = picks.all(hf_client=client)
            assert "v/Qwen-VL-GGUF" in asked
            asked.clear()
            picks.reset()
            hf_client.repo_has_mmproj.cache_clear()
            second = picks.all(hf_client=client)
        finally:
            hf_client.repo_has_mmproj.cache_clear()

        assert {m.hf_repo for m in second} == {m.hf_repo for m in first}
        assert "v/Qwen-VL-GGUF" in asked

    def test_reset_drops_the_memo(self, monkeypatch) -> None:
        from lilbee.catalog.picks import get_picks, reset_picks

        calls = _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})
        get_picks(hf_client=get_services().hf_client)
        before = len(calls)
        reset_picks()
        get_picks(hf_client=get_services().hf_client)

        assert len(calls) > before


class TestMultiTagFanout:
    @staticmethod
    def _fetch_by_tag(monkeypatch, pages: dict[str, list[CatalogModel]]) -> list[dict]:
        """Route hf_client.fetch_models to per-tag lists; return the call log."""
        from lilbee.app.services import get_services

        calls: list[dict] = []

        def fake(**kw):
            calls.append(kw)
            return HfPage(models=list(pages.get(str(kw.get("pipeline_tag")), [])))

        monkeypatch.setattr(get_services().hf_client, "fetch_models", fake)
        return calls

    def test_embedding_picks_draw_from_both_pipeline_tags(self, monkeypatch) -> None:
        """A repo listed only under sentence-similarity is still picked."""
        from lilbee.catalog.picks import picks_for

        gte = _model("e/gte-base-GGUF", "embedding", 100_000_000)
        nomic = _model("nomic-ai/nomic-embed-text-v1.5-GGUF", "embedding", 150_000_000)
        calls = self._fetch_by_tag(
            monkeypatch,
            {"feature-extraction": [gte], "sentence-similarity": [nomic]},
        )
        repos = [
            m.hf_repo for m in picks_for(ModelTask.EMBEDDING, hf_client=get_services().hf_client)
        ]

        assert repos == ["e/gte-base-GGUF", "nomic-ai/nomic-embed-text-v1.5-GGUF"]
        assert {"feature-extraction", "sentence-similarity"} <= {c["pipeline_tag"] for c in calls}

    def test_trending_concat_dedupes_a_repo_listed_under_both_tags(self, monkeypatch) -> None:
        from lilbee.catalog.picks import picks_for

        gte = _model("e/gte-base-GGUF", "embedding", 100_000_000)
        self._fetch_by_tag(
            monkeypatch,
            {"feature-extraction": [gte], "sentence-similarity": [gte]},
        )
        repos = [
            m.hf_repo for m in picks_for(ModelTask.EMBEDDING, hf_client=get_services().hf_client)
        ]

        assert repos == ["e/gte-base-GGUF"]

    def test_trending_merges_tags_by_score_not_tag_order(self, monkeypatch) -> None:
        """Tag one must not fill the quota when tag two trends higher."""
        from dataclasses import replace

        from lilbee.catalog.picks import _fetch_trending, _ProjectorReads

        low = [
            replace(_model("e/low-embed-a-GGUF", "embedding", 100_000_000), trending_score=1),
            replace(_model("e/low-embed-b-GGUF", "embedding", 100_000_000), trending_score=2),
        ]
        high = [
            replace(_model("e/high-embed-a-GGUF", "embedding", 100_000_000), trending_score=9),
            replace(_model("e/high-embed-b-GGUF", "embedding", 100_000_000), trending_score=8),
        ]
        self._fetch_by_tag(
            monkeypatch,
            {"feature-extraction": low, "sentence-similarity": high},
        )
        got = _fetch_trending(
            ModelTask.EMBEDDING,
            100,
            needed=2,
            hf_client=get_services().hf_client,
            reads=_ProjectorReads({}),
        )

        assert [m.hf_repo for m in got] == ["e/high-embed-a-GGUF", "e/high-embed-b-GGUF"]


class TestTrendingRequest:
    def test_requests_the_trending_ranking(self, monkeypatch) -> None:
        from lilbee.catalog.picks import TRENDING_SORT, get_picks

        calls = _stub_fetch(monkeypatch, {"chat": _CHAT_CANDIDATES})
        get_picks(hf_client=get_services().hf_client)

        assert calls
        assert all(c["sort"] == TRENDING_SORT for c in calls)


class TestBackoffAndConcurrency:
    def test_a_failed_resolution_is_not_retried_until_the_backoff_expires(
        self, monkeypatch
    ) -> None:
        """A degraded network must not turn every read into a fresh fan-out."""
        from lilbee.catalog import picks as picks_mod
        from lilbee.catalog.picks import get_picks

        monkeypatch.setattr(picks_mod, "_RETRY_BACKOFF_S", 3600.0)
        calls = _stub_fetch(monkeypatch, {})
        assert get_picks(hf_client=get_services().hf_client) == ()
        after_first = len(calls)

        assert get_picks(hf_client=get_services().hf_client) == ()
        assert len(calls) == after_first  # inside the backoff, no refetch

    def test_a_set_landed_by_another_thread_wins(self, monkeypatch) -> None:
        """A slow resolver must not clobber a complete set that arrived first."""
        from lilbee.catalog import picks as picks_mod

        monkeypatch.setattr(picks_mod, "repo_has_mmproj", lambda r: True)
        _stub_fetch(monkeypatch, _ALL_ROLES)
        picks = picks_mod.ModelPicks()
        landed = tuple(_CHAT_CANDIDATES[:1])

        real_resolve = picks_mod._resolve_picks

        def resolve_then_race(**kwargs: object) -> tuple:
            result = real_resolve(**kwargs)
            picks._picks = landed  # another thread completes mid-fetch
            picks._complete = True
            return result

        monkeypatch.setattr(picks_mod, "_resolve_picks", resolve_then_race)
        assert picks.all(hf_client=get_services().hf_client) == landed
