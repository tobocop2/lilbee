"""Recorded Hub records of real repos: which are drafters, and what a pull takes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from lilbee.app.services import get_services
from lilbee.catalog import compat, download, hf_client
from lilbee.catalog.header_probe import GgufHeader, local_header
from lilbee.catalog.query import build_adhoc_entry
from lilbee.catalog.refs import GGUF_GLOB
from lilbee.catalog.types import ModelFormat
from lilbee.providers.fleet.engines import LLAMA

pytestmark = pytest.mark.real_hf_client

_RECORDS = json.loads(
    (Path(__file__).parent / "fixtures" / "drafter_records.json").read_text(encoding="utf-8")
)

# The repos of the table that hold a model which answers on its own.
_FULL = frozenset(
    {
        "aiohow/ERNIE-5.5-Flash-Preview-GGUF-MTP",
        "Harsha001/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-StrixHalo-GGUF",
        "peasantsmith/GLM-5.3-Flash-Maya-GGUF",
        "DmitryDB/GLM-5.3-Flash-apex-flash-1-abliterated-Maya-GGUF",
        "kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF",
        "DmitryDB/Qwen4-35B-A3B-Cyber-MTP-GGUF",
        "ironbcc/gemma-4-26B-A4B-it-MTP-GGUF",
        "mradermacher/DFlash-Qwen3.5-27B-Uncensored-GGUF",
        "ManniX-ITA/JackOD-9B-Coder-MTP-DFlash-GGUF",
        "gsrunion/Qwen3.6-35B-A3B-ROCmFP4-STRIX_LEAN-DFLASH-GGUF",
        "Soulfate24/Ornith-1.5-9B-MTP-DFlash-Paretrix-GGUF",
        "Soulfate24/Nanbeige4.3-3B-DFlash2-Paretrix-GGUF",
    }
)


class _Hub:
    """One recorded repo behind ``model_info`` and the header probe."""

    def __init__(self, monkeypatch, record: str, header: str, files: dict[str, int]) -> None:
        self.reads = 0
        self.header = header
        info = SimpleNamespace(
            id="a/model-GGUF",
            siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in files.items()],
            downloads=1,
            pipeline_tag="text-generation",
            card_data=None,
            tags=["gguf"],
            gguf={"architecture": record} if record else None,
            config=None,
            safetensors=None,
        )

        def model_info(_api, _repo, **_kwargs):
            self.reads += 1
            return info

        monkeypatch.setattr(hf_client.HfApi, "model_info", model_info)
        monkeypatch.setattr(compat, "probe_header", self.probe)

    def probe(self, _url: str) -> GgufHeader:
        self.reads += 1
        return GgufHeader(architecture=self.header)

    def helper(self) -> bool:
        row = get_services().hf_client.fetch_model("a/model-GGUF", ModelFormat.GGUF)
        assert row is not None
        return row.helper


@pytest.mark.parametrize("repo", _RECORDS, ids=lambda r: r["repo"])
def test_the_table_of_real_repos(monkeypatch, repo) -> None:
    hub = _Hub(monkeypatch, repo["record"], repo["header"], repo["files"])

    assert hub.helper() is (repo["repo"] not in _FULL)


def test_a_record_that_is_not_a_drafter_costs_no_extra_read(monkeypatch) -> None:
    hub = _Hub(monkeypatch, "qwen35", "dflash", {"model-DFlash-Q8_0.gguf": 5})

    assert not hub.helper()
    assert hub.reads == 1


def test_a_drafter_record_with_an_unreadable_header_stays_offered(monkeypatch) -> None:
    hub = _Hub(monkeypatch, "dflash", "", {"model-Q8_0.gguf": 5})

    assert not hub.helper()


@pytest.mark.parametrize(
    ("files", "helper"),
    [(["model-DFlash2-Q4_K_M.gguf"], True), (["model-Q4_K_M.gguf"], False)],
)
def test_the_name_decides_only_without_a_record(monkeypatch, files, helper) -> None:
    repo = files[0].removesuffix("-Q4_K_M.gguf")
    hub = _Hub(monkeypatch, "", "", dict.fromkeys(files, 5))

    row = get_services().hf_client._catalog_row(
        {"id": f"a/{repo}", "siblings": [{"rfilename": f} for f in files]}, ModelFormat.GGUF
    )

    assert row is not None
    assert row.helper is helper
    assert hub.reads == 0


def _resolved(headers: dict[str, GgufHeader], named: str = GGUF_GLOB) -> str:
    """The file a pull takes from a repo of *headers*, the catalog row naming *named*."""
    entry = build_adhoc_entry("a/model-GGUF", gguf_filename=named)
    with (
        mock.patch.object(download, "_repo_sibling_files", return_value=list(headers)),
        mock.patch.object(download, "file_header", side_effect=lambda _r, n: headers[n]),
        mock.patch.object(download, "repo_role", return_value=None),
    ):
        return download.resolve_filename(entry, LLAMA)


def _arch(architecture: str, file_type: str = "model") -> GgufHeader:
    return GgufHeader(architecture=architecture, file_type=file_type)


def test_a_pull_never_takes_an_importance_matrix() -> None:
    headers = {
        "imatrix.gguf": _arch("", "imatrix"),
        "mtp-DFlash-Q8_0.gguf": _arch("dflash"),
        "model-Paretrix.gguf": _arch("qwen35"),
    }

    assert _resolved(headers) == "model-Paretrix.gguf"


def test_the_header_skips_a_drafter_its_name_does_not_show() -> None:
    headers = {
        "DStrix/model-DStrix-Q4_0.gguf": _arch("dflash"),
        "IQ1_S/model-IQ1_S.gguf": _arch("llama"),
    }

    assert _resolved(headers) == "IQ1_S/model-IQ1_S.gguf"


def test_a_catalog_row_that_names_the_drafter_pulls_the_full_model() -> None:
    headers = {
        "gemma-it-assistant-Q4_K_M.gguf": _arch("gemma4-assistant"),
        "gemma-it-Q8_0.gguf": _arch("gemma4"),
    }

    assert _resolved(headers, named="gemma-it-assistant-Q4_K_M.gguf") == "gemma-it-Q8_0.gguf"


def test_a_drafter_repo_pulled_by_name_still_resolves() -> None:
    headers = {"LFM3-1.7B-DFlash2-Q4_K_M.gguf": _arch("dflash")}

    assert _resolved(headers) == "LFM3-1.7B-DFlash2-Q4_K_M.gguf"


def _drafter_row() -> dict[str, object]:
    return {
        "id": "a/model-GGUF",
        "siblings": [{"rfilename": "model-Q8_0.gguf"}],
        "gguf": {"architecture": "dflash"},
    }


def test_a_companion_that_is_no_model_is_passed_over(monkeypatch) -> None:
    hub = _Hub(monkeypatch, "dflash", "", {"mmproj-F16.gguf": 9, "model-Q8_0.gguf": 5})
    headers = iter([_arch("", "mmproj"), _arch("dflash")])
    monkeypatch.setattr(compat, "probe_header", lambda _url: next(headers))

    assert hub.helper()


def test_the_weights_header_is_read_once_for_a_repo(monkeypatch) -> None:
    hub = _Hub(monkeypatch, "dflash", "dflash", {"model-Q8_0.gguf": 5})
    client = get_services().hf_client

    rows = [client._catalog_row(_drafter_row(), ModelFormat.GGUF) for _ in range(2)]

    assert [row.helper for row in rows if row is not None] == [True, True]
    assert hub.reads == 2


def test_a_drafter_record_stays_offered_when_the_sizes_cannot_be_read(monkeypatch) -> None:
    def offline(_api, _repo, **_kwargs):
        raise OSError("no route")

    monkeypatch.setattr(hf_client.HfApi, "model_info", offline)

    row = get_services().hf_client._catalog_row(_drafter_row(), ModelFormat.GGUF)

    assert row is not None
    assert not row.helper


def test_a_drafter_record_of_a_repo_with_no_model_file_stays_offered(monkeypatch) -> None:
    hub = _Hub(monkeypatch, "dflash", "dflash", {"model-Q8_0.gguf": 5})
    monkeypatch.setattr(compat, "probe_header", lambda _url: _arch("", "imatrix"))

    assert not hub.helper()


def test_a_file_that_cannot_be_opened_states_no_architecture(tmp_path: Path) -> None:
    assert local_header(tmp_path / "gone.gguf") == GgufHeader()


def test_the_largest_file_answers_for_the_weights(monkeypatch) -> None:
    hub = _Hub(monkeypatch, "dflash", "", {"mtp-draft.gguf": 1, "model-Q8_0.gguf": 9})
    monkeypatch.setattr(
        compat, "probe_header", lambda url: _arch("llama" if "model-Q8_0" in url else "dflash")
    )

    assert not hub.helper()
