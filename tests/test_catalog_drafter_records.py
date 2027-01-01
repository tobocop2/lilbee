"""Recorded Hub records of real repos: which are drafters, and what a pull takes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx2
import pytest
from huggingface_hub.errors import HfHubHTTPError

from lilbee.app.services import get_services
from lilbee.catalog import compat, download, hf_client
from lilbee.catalog.content import is_drafter_arch, is_drafter_file
from lilbee.catalog.header_probe import GgufHeader, local_header
from lilbee.catalog.query import build_adhoc_entry
from lilbee.catalog.refs import GGUF_GLOB
from lilbee.catalog.types import READ_FAILURE_TEXT, HubReadError, ModelFormat, ReadFailure
from lilbee.providers.fleet.engines import LLAMA

pytestmark = pytest.mark.real_hf_client

_RECORDS = json.loads(
    (Path(__file__).parent / "fixtures" / "drafter_records.json").read_text(encoding="utf-8")
)

# Full models that the Hub record lists as a drafter: a list hides them, their file does not.
_FULL_LISTED_AS_DRAFTER = frozenset(
    {
        "aiohow/ERNIE-5.5-Flash-Preview-GGUF-MTP",
        "Harsha001/DeepSeek-V4.1-Flash-1017-Uncensored-GSQ-RCO-StrixHalo-GGUF",
        "peasantsmith/GLM-5.3-Flash-Maya-GGUF",
        "DmitryDB/GLM-5.3-Flash-apex-flash-1-abliterated-Maya-GGUF",
        "kingjones777/Muse-Glimmer-30B-ROCmFP4-Strix-Halo-DFlash-GGUF",
        "DmitryDB/Qwen4-35B-A3B-Cyber-MTP-GGUF",
        "ironbcc/gemma-4-26B-A4B-it-MTP-GGUF",
    }
)

# Full models that the Hub record lists as one.
_FULL = frozenset(
    {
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
        self.probed: list[str] = []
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

    def probe(self, url: str) -> GgufHeader:
        self.probed.append(url)
        return GgufHeader(architecture=self.header)

    def helper(self) -> bool:
        row = get_services().hf_client.fetch_model("a/model-GGUF", ModelFormat.GGUF)
        assert row is not None
        return row.helper


@pytest.mark.parametrize("repo", _RECORDS, ids=lambda r: r["repo"])
def test_a_list_row_follows_the_record_and_reads_no_header(monkeypatch, repo) -> None:
    hub = _Hub(monkeypatch, repo["record"], repo["header"], repo["files"])

    assert hub.helper() is (repo["repo"] not in _FULL)
    assert (hub.reads, hub.probed) == (1, [])


@pytest.mark.parametrize("repo", _RECORDS, ids=lambda r: r["repo"])
def test_the_file_of_one_repo_says_what_it_holds(monkeypatch, repo) -> None:
    hub = _Hub(monkeypatch, repo["record"], repo["header"], repo["files"])

    arch = get_services().hf_client.weights_arch("a/model-GGUF")

    assert is_drafter_arch(arch) is (repo["repo"] not in _FULL | _FULL_LISTED_AS_DRAFTER)
    assert len(hub.probed) == 1


@pytest.mark.parametrize(
    ("files", "read"),
    [
        ({"mmproj-F16.gguf": 20, "mtp-draft.gguf": 1, "model-Q8_0.gguf": 9}, "model-Q8_0.gguf"),
        ({"weights.bin": 90, "mtp-draft.gguf": 1, "model-Q8_0.gguf": 9}, "model-Q8_0.gguf"),
        (
            {"draft.gguf": 5, "model-00001-of-00002.gguf": 4, "model-00002-of-00002.gguf": 4},
            "model-00001-of-00002.gguf",
        ),
    ],
    ids=["projector", "other-format", "split"],
)
def test_the_largest_weights_file_answers(monkeypatch, files, read) -> None:
    hub = _Hub(monkeypatch, "dflash", "llama", files)

    assert get_services().hf_client.weights_arch("a/model-GGUF") == "llama"
    assert [url.rsplit("/", 1)[-1] for url in hub.probed] == [read]


@pytest.mark.parametrize("files", [{"model-Q8_0.gguf": 5}, {"mmproj-F16.gguf": 5}])
def test_a_file_that_cannot_be_read_is_no_answer(monkeypatch, files) -> None:
    _Hub(monkeypatch, "dflash", "", files)

    with pytest.raises(HubReadError, match="could not be read"):
        get_services().hf_client.weights_arch("a/model-GGUF")


@pytest.mark.parametrize(
    ("status", "failure"),
    [(429, ReadFailure.REFUSED), (503, ReadFailure.UNREACHABLE), (None, ReadFailure.UNREACHABLE)],
)
def test_a_repo_that_cannot_be_read_is_no_answer(monkeypatch, status, failure) -> None:
    def fail(_api, _repo, **_kwargs):
        if status is None:
            raise OSError("no route")
        request = httpx2.Request("GET", "https://hub.test/api/models/a")
        raise HfHubHTTPError("failed", response=httpx2.Response(status, request=request))

    monkeypatch.setattr(hf_client.HfApi, "model_info", fail)

    with pytest.raises(HubReadError) as raised:
        get_services().hf_client.weights_arch("a/model-GGUF")

    assert str(raised.value) == READ_FAILURE_TEXT[failure]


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


def _counted(tensors: int, blocks: int, architecture: str = "qwen35") -> GgufHeader:
    return GgufHeader(
        architecture=architecture,
        file_type="model",
        tensor_count=tensors,
        block_count=blocks,
    )


@pytest.mark.parametrize(
    "headers",
    [
        {"LFM3-1.7B-DFlash2-Q4_K_M.gguf": _arch("dflash")},
        {"atlas-head-Q8_0.gguf": _counted(18, 65)},
        {"head-a-Q4_K_M.gguf": _counted(27, 41), "head-b-Q8_0.gguf": _arch("eagle3")},
    ],
)
def test_a_repo_of_drafters_alone_is_refused(headers) -> None:
    with pytest.raises(RuntimeError, match="holds only a drafter"):
        _resolved(headers)


@pytest.mark.parametrize(
    ("head", "model", "blocks"),
    [
        ("mtp-mariner-95b-Q6_K.gguf", "mariner-95b-S.gguf", 41),
        ("orchard-27b-FastHead-32K.gguf", "orchard-27b-Q6_K_P.gguf", 65),
    ],
)
def test_a_pull_by_repo_skips_a_head_of_the_same_architecture(head, model, blocks) -> None:
    headers = {head: _counted(27, blocks), model: _counted(753, blocks)}

    assert _resolved(headers) == model
    assert _resolved(headers, named=head) == model


@pytest.mark.parametrize(
    ("tensors", "blocks", "name", "drafter"),
    [
        (18, 65, "head.gguf", True),
        (40, 41, "head.gguf", True),
        (41, 41, "model.gguf", False),
        (753, 41, "model.gguf", False),
        (12, 0, "model.gguf", False),
        (0, 41, "model.gguf", False),
        (5, 41, "model-00001-of-00009.gguf", False),
    ],
)
def test_a_file_with_fewer_tensors_than_layers_is_a_drafter(tensors, blocks, name, drafter) -> None:
    assert is_drafter_file(_counted(tensors, blocks), name) is drafter


def test_a_file_that_cannot_be_opened_states_no_architecture(tmp_path: Path) -> None:
    assert local_header(tmp_path / "gone.gguf") == GgufHeader()


# The header values of the helper files below come from public repositories, read on 2027-01-01.
@pytest.mark.parametrize(
    "headers",
    [
        {"mmproj-model-f16.gguf": _arch("clip", "")},
        {
            "mmproj-SmolVLM2-2.2B-Instruct-f16.gguf": _arch("clip", "clip-vision"),
            "mmproj-SmolVLM2-500M-Video-Instruct-f16.gguf": _arch("clip", "clip-vision"),
        },
    ],
)
def test_a_repo_of_projectors_alone_is_refused_whatever_type_they_state(headers) -> None:
    with pytest.raises(RuntimeError, match="No GGUF model weights found"):
        _resolved(headers)


def test_a_pull_takes_the_model_beside_a_projector_that_states_no_type() -> None:
    headers = {"mmproj-Q4_K_M.gguf": _arch("clip", ""), "model-Q8_0.gguf": _arch("qwen2vl")}

    assert _resolved(headers) == "model-Q8_0.gguf"
    assert _resolved(headers, named="mmproj-Q4_K_M.gguf") == "model-Q8_0.gguf"


def test_a_repo_of_one_dspark_drafter_is_refused() -> None:
    name = "DeepSeek-V4-Flash-DSpark-Drafter-MXFP4-Q8_0.gguf"
    headers = {name: _counted(81, 0, "deepseek_v4_flash_dspark_draft")}

    with pytest.raises(RuntimeError, match="holds only a drafter"):
        _resolved(headers)
