"""The readers that take each engine's architecture set from its source."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "gen_supported_archs.py"


@pytest.fixture(scope="module")
def tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gen_supported_archs", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _loader(*arms: str) -> str:
    body = "\n".join(arms)
    return f"fn from_causal_lm_name(name: &str) {{ match name {{\n{body}\nother => bail!() }} }}"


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
            "mistralrs-core/src/gguf/mod.rs": "pub enum GGUFArchitecture {\n    Alpha,\n}",
        }
    )
    sets = tool.mistral_sets(source)
    vision = {"FirstModel", "SecondModel", "ThirdModel", "FourthModel"}
    assert sets["MISTRALRS_VISION_CLASSES"] == vision
    assert sets["MISTRALRS_CHAT_CLASSES"] == vision | {"OneModel"}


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
    source = tool.Source(
        {"gguf-py/gguf/constants.py": constants, "conversion/some.py": conversion}
    )
    assert tool.converter_map(source) == {"SomeForConditionalGeneration": "qwen2vl"}
