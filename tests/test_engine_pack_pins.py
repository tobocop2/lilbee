"""The committed pack record agrees with the sha256 and size that the release assets state.

The table below is copied from the release assets API (the digest and size of each asset), not
read from the record, so a hand edit of the record fails here.
"""

from __future__ import annotations

import json
from importlib import resources

import pytest

from lilbee.providers.fleet.engine_record import RECORD_FILE

PUBLISHED = {
    "lilbee_engine_ik_llama_cpp-0+gitacb18b1da8df-3.cuda-py3-none-manylinux_2_34_x86_64.whl": (
        "46eab66cd206a58ecd4b5164a31ce11972cac620de0fe19cfb014499f886dda2",
        1131343964,
    ),
    "lilbee_engine_ik_llama_cpp-0+gitacb18b1da8df-4.cpu-py3-none-manylinux_2_34_x86_64.whl": (
        "f54f8067f0f7d62a8c46aec0cc06f2d6e34f49fb74de6a9e012db57931548b3f",
        17348432,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-1.openvino-py3-none-manylinux_2_34_x86_64.whl": (
        "99a8d74b44b8ed48b1b4f9eb409d46c7acd54cbe56bc354a41891c75cc37ba2c",
        94297147,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-3.cpu-py3-none-manylinux_2_34_x86_64.whl": (
        "4c5dfa351e8baa59e99df0b08cf0ec097f97a5c9cdfdf80ebcb5665cfb90770b",
        45856888,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-3.cuda-py3-none-manylinux_2_34_x86_64.whl": (
        "39bc41d7ae80c5ae3971a576581cf5849d2cd76714bdc2fc53b735aa3dd0664d",
        671350130,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-3.metal-py3-none-macosx_14_0_arm64.whl": (
        "99058e20d0e5cb8241187c2fc95f52f9ef840e6aedfb03dd25ba44ac7b4f8537",
        42372998,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-3.rocm-py3-none-manylinux_2_34_x86_64.whl": (
        "db9cffd80df56eb2d3f6c245844e99271c0103881d092d687aae3ed071106e03",
        507364803,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-3.vulkan-py3-none-manylinux_2_34_x86_64.whl": (
        "4291bf88c0bf58918c4e66ac7eae0f5b2b79497a44076f04bbe87da1198a6f8f",
        56254453,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-4.cpu-py3-none-win_amd64.whl": (
        "3ada06318c4b2d4a63b2ac772a0ccc90bb7de23b48f2e87bcf52d427711a0cd6",
        51993057,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-4.cuda-py3-none-win_amd64.whl": (
        "ae205af3bfd9224760884630cfb0bde328597cf4f6378c9631fd28fc01a377fd",
        709881758,
    ),
    "lilbee_engine_llama_cpp-1.12032.1-4.vulkan-py3-none-win_amd64.whl": (
        "6285fad074767caebc53dd5ed42ca522d28ddabbef3240f3d53968927b74a987",
        64952399,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cpu-py3-none-manylinux_2_35_x86_64.whl": (
        "35c70ed067923c185a5275d57c8582c9efac087022fc2b7d5486f6385e9b7ee6",
        36675722,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cpu-py3-none-win_amd64.whl": (
        "f4c22d36171ff99d9e8ec9a11fd46cc0d2edb84fd31bc6194e981304ee377cd7",
        33421613,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cuda_sm100-py3-none-manylinux_2_35_x86_64.whl": (
        "a027766de06b18e2ede8234c08f17d1d4236e5034e62a9eb4950aa7f20402f81",
        1121620966,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cuda_sm120-py3-none-manylinux_2_35_x86_64.whl": (
        "83bbfc1c7e20780707b5990fba0386df3a625abf6dd6ca60341efe0cbb42de01",
        1118555961,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cuda_sm80-py3-none-manylinux_2_35_x86_64.whl": (
        "07976991691ce2188eaa4a43293ae7fbb85dac253e8f79bc3cc3fc2f3ee43eae",
        1119497348,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cuda_sm86-py3-none-manylinux_2_35_x86_64.whl": (
        "74f15bf25cb9112947175b513533a6438d87016a66c5edaa4dc9de19813b3e2f",
        1118748956,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cuda_sm89-py3-none-manylinux_2_35_x86_64.whl": (
        "fbd58aa532ba8f1a6491b4be9c90a247534e25f97d7474f0b0c2fc4d41c3629e",
        1096363057,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.cuda_sm90-py3-none-manylinux_2_35_x86_64.whl": (
        "9547e8afe2ddcb8a94eea4ac20cc2ba76222adc324d2aa51491b90110173cb44",
        1104148600,
    ),
    "lilbee_engine_mistral_rs-0.9.5-2.metal-py3-none-macosx_15_0_arm64.whl": (
        "f21ef879a4072e4ba3a98910eb87908ae7a219c8d8c0cfbe4a715de3e5f1019a",
        50923670,
    ),
    "lilbee_engine_mlx-0.32.2-2.metal-py3-none-macosx_14_0_arm64.whl": (
        "4575ae20ba50b79b738fccd1cc0502afc3b2402e1c2c1042b7087499df8c1d22",
        116249530,
    ),
    "lilbee_engine_ovms-2026.4.1-1.openvino-py3-none-manylinux_2_35_x86_64.whl": (
        "f129ed040dfe14ed36099de01f473ca9bb2222965af1292cd5a6e1ca87f2c40d",
        208660397,
    ),
    "lilbee_engine_ovms-2026.4.1-1.openvino-py3-none-win_amd64.whl": (
        "d5fc875d08ba7d5671a66123cc3136686c3db469e07fafc84baa3773b376eb42",
        114525433,
    ),
    "lilbee_engine_tei-1.9.4-1.cpu-py3-none-manylinux_2_34_x86_64.whl": (
        "a92f666c0cdc825f173c3e29486c409a4b5435d037f57d3a60f970844eaf09b8",
        13045675,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm100-py3-none-manylinux_2_34_x86_64.whl": (
        "81a98b2491bcbbb04ea9cb2f92e3d0d5b9f6d89867db5b7d096f0245ee2d90ec",
        690828056,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm120-py3-none-manylinux_2_34_x86_64.whl": (
        "fd1758bd4045ab1116e6b440f7c2049c2f299df046994bebe5358e52b12848cd",
        690093895,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm75-py3-none-manylinux_2_34_x86_64.whl": (
        "d9de7a6fc491ce148296e9df570f429507591526053327991a6751f2736662fa",
        601644316,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm80-py3-none-manylinux_2_34_x86_64.whl": (
        "0bd416bdad404a89838464025d53fe876adc26d80e7ae636524195f562d8bfc7",
        683480360,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm86-py3-none-manylinux_2_34_x86_64.whl": (
        "5438eaaf0fbaadf9ce98ee204157894fbc4623bd2b49ffbbd4359f4193c0ea71",
        683087020,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm89-py3-none-manylinux_2_34_x86_64.whl": (
        "0ed7c8d945ba4f465c038b814e46cd878ea65e63a0655912a602bf02a32556fc",
        682557282,
    ),
    "lilbee_engine_tei-1.9.4-2.cuda_sm90-py3-none-manylinux_2_34_x86_64.whl": (
        "c81bc81f80e96bd4ded7f94ad9839311893868b07628e50aa050908e7a1f2fc9",
        685103809,
    ),
    "lilbee_engine_tei-1.9.4-1.metal-py3-none-macosx_14_0_arm64.whl": (
        "adef1ba024f7fd18e65f335820cd9d6169eee5a3ca823108650bf67a45afed04",
        9494777,
    ),
}

RECORD = json.loads(
    resources.files("lilbee.providers.fleet").joinpath(RECORD_FILE).read_text(encoding="utf-8")
)


def test_the_record_lists_each_published_wheel_and_no_other() -> None:
    assert PUBLISHED
    assert sorted(row["file"] for row in RECORD) == sorted(PUBLISHED)


@pytest.mark.parametrize("row", RECORD, ids=[row["file"] for row in RECORD])
def test_each_row_has_the_published_sha256_and_size(row: dict[str, object]) -> None:
    assert (row["sha256"], row["size"]) == PUBLISHED[str(row["file"])]


def test_every_llama_row_names_the_release_built_with_the_bumped_helpers() -> None:
    """The release before this one ships gguf-parser v0.27.0 and llama-swap v267."""
    rows = [
        r
        for r in RECORD
        if str(r["file"]).startswith("lilbee_engine_llama_cpp-")
        and ".openvino-" not in str(r["file"])
    ]
    assert len(rows) == 8
    assert {str(r["url"]).rsplit("/", 2)[1] for r in rows} == {"engine-packs-20261121-llama"}


def test_the_mlx_row_is_the_apple_silicon_wheel_of_its_release() -> None:
    rows = [r for r in RECORD if str(r["file"]).startswith("lilbee_engine_mlx-")]
    assert [r["file"] for r in rows] == [
        "lilbee_engine_mlx-0.32.2-2.metal-py3-none-macosx_14_0_arm64.whl"
    ]
    assert str(rows[0]["url"]).rsplit("/", 2)[1] == "engine-packs-20261207-ik4-mlx2"


def test_the_openvino_row_names_the_release_that_holds_its_wheel() -> None:
    rows = [r for r in RECORD if str(r["file"]).startswith("lilbee_engine_llama_cpp-")]
    rows = [r for r in rows if ".openvino-" in str(r["file"])]
    assert len(rows) == 1
    assert str(rows[0]["url"]).rsplit("/", 2)[1] == "engine-packs-20261130-openvino"
