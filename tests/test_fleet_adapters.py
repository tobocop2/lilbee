"""Tests for multi-GPU role specs and the llama-server argv builder."""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.core.config.enums import RerankerType
from lilbee.providers.base import ProviderErrorKind
from lilbee.providers.fleet import adapters
from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet.adapters import (
    LLM_RERANK_SPEC,
    ROLE_SPECS,
    RankPoolingMissingError,
    build_server_argv,
    embed_spec,
    expert_offload_patterns,
    override_tensor_value,
    rerank_spec,
    resolve_rerank_mode,
)
from lilbee.providers.fleet.engines.base import LaunchRequest
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole


def test_every_worker_role_has_a_spec() -> None:
    assert set(ROLE_SPECS) == set(WorkerRole)


def test_all_roles_are_server_capable() -> None:
    assert all(spec.server_capable for spec in ROLE_SPECS.values())


def test_embed_spec_carries_embeddings_flag() -> None:
    assert "--embeddings" in ROLE_SPECS[WorkerRole.EMBED].extra_args
    assert ROLE_SPECS[WorkerRole.EMBED].endpoint_path == "/v1/embeddings"


def test_rerank_spec_is_the_rerank_endpoint_of_a_rank_pooled_server() -> None:
    spec = ROLE_SPECS[WorkerRole.RERANK]
    assert spec.endpoint_path == "/v1/rerank"
    assert spec.extra_args == ("--embeddings", "--pooling", "rank")
    assert "--reranking" not in spec.extra_args


def test_build_argv_adds_mmproj_for_vision() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.VISION],
        model_path=Path("/models/vision.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=8192,
        mmproj=Path("/models/mmproj.gguf"),
    )
    assert argv[argv.index("--mmproj") + 1] == str(Path("/models/mmproj.gguf"))


def test_build_argv_single_device_has_no_tensor_split() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=4,
        ctx_per_slot=4096,
    )
    assert "--tensor-split" not in argv
    # str(Path) renders with the platform separator (backslash on Windows).
    assert argv[:3] == [str(Path("/bin/llama-server")), "--model", str(Path("/models/chat.gguf"))]
    assert "--cont-batching" in argv
    # total ctx = per-slot * slots
    assert argv[argv.index("--ctx-size") + 1] == str(4096 * 4)
    assert argv[argv.index("--parallel") + 1] == "4"


def test_build_argv_multi_device_without_a_ratio_leaves_the_split_to_the_engine() -> None:
    # A multi-device plan that carries no ratio is the tight placement, which
    # exists to let the engine keep what fits and spill the rest. The engine
    # aborts its fit pass when tensor_split is user-set, so inventing an even
    # split here would force every layer onto the cards and OOM the load.
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0, 1),
        n_gpu_layers=-1,
        slots=2,
        ctx_per_slot=4096,
    )
    assert "--tensor-split" not in argv


def test_build_argv_uses_proportional_tensor_split() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0, 1),
        n_gpu_layers=-1,
        slots=2,
        ctx_per_slot=4096,
        tensor_split=(21, 14),
    )
    assert argv[argv.index("--tensor-split") + 1] == "21,14"


def test_build_argv_appends_role_extra_args() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.EMBED],
        model_path=Path("/models/embed.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=2048,
    )
    assert "--embeddings" in argv


def test_build_argv_flash_attn_value() -> None:
    # llama.cpp v0.3.20 (vendored f49e9178) takes --flash-attn [on|off|auto].
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=4,
        ctx_per_slot=4096,
        flash_attn="on",
    )
    assert argv[argv.index("--flash-attn") + 1] == "on"


def test_build_argv_cache_type_sets_k_and_v() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=4,
        ctx_per_slot=4096,
        cache_type="q8_0",
    )
    assert argv[argv.index("--cache-type-k") + 1] == "q8_0"
    assert argv[argv.index("--cache-type-v") + 1] == "q8_0"


def test_build_argv_batch_size_raises_both_batch_and_ubatch() -> None:
    # Embeddings: the server forces n_batch = n_ubatch and defaults n_ubatch to
    # 512, so a full-context embed needs --ubatch-size raised, not just --batch-size.
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.EMBED],
        model_path=Path("/models/embed.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=8192,
        batch_size=8192,
    )
    assert argv[argv.index("--batch-size") + 1] == "8192"
    assert argv[argv.index("--ubatch-size") + 1] == "8192"


def test_build_argv_leaves_the_thread_count_alone_on_an_unconstrained_host(monkeypatch) -> None:
    """llama-server counts physical math cores and skips efficiency cores itself.

    Where nothing caps this process, that default is better informed than any
    count lilbee could compute.
    """
    monkeypatch.setattr(adapters, "engine_thread_count", lambda: None)
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.VISION],
        model_path=Path("/models/vision.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
    )
    assert "--threads" not in argv
    assert "--threads-batch" not in argv


def test_build_argv_caps_threads_at_the_cpu_budget_when_one_applies(monkeypatch) -> None:
    monkeypatch.setattr(adapters, "engine_thread_count", lambda: 8)
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
    )
    assert argv[argv.index("--threads") + 1] == "8"
    # llama-server's batch threads default to --threads, so one flag covers both.
    assert "--threads-batch" not in argv


def test_build_argv_omits_optional_flags_by_default() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=4,
        ctx_per_slot=4096,
    )
    for flag in ("--flash-attn", "--cache-type-k", "--cache-type-v", "--batch-size"):
        assert flag not in argv


def test_chat_server_spec_enables_jinja() -> None:
    from lilbee.providers.fleet.adapters import ROLE_SPECS
    from lilbee.providers.roles import WorkerRole

    # --jinja is what makes the chat server render the model template and parse
    # native tool calls; tool-calling depends on it being present.
    assert "--jinja" in ROLE_SPECS[WorkerRole.CHAT].extra_args


def test_chat_server_spec_extracts_reasoning_server_side() -> None:
    from lilbee.providers.fleet.adapters import ROLE_SPECS
    from lilbee.providers.roles import WorkerRole

    # The server parses every model's native reasoning dialect (<think>, gpt-oss
    # harmony) into reasoning_content; 'none' would leak raw dialect tokens into
    # answers. The chat client keeps the extracted reasoning as separate parts.
    extra_args = ROLE_SPECS[WorkerRole.CHAT].extra_args
    idx = extra_args.index("--reasoning-format")
    assert extra_args[idx + 1] == "deepseek"


def test_chat_server_spec_disables_assistant_prefill() -> None:
    from lilbee.providers.fleet.adapters import ROLE_SPECS
    from lilbee.providers.roles import WorkerRole

    # With prefill on, the server treats a trailing assistant message as text to
    # continue, and rejects two of them outright. Agents send both shapes, so the
    # chat server must read a trailing assistant message as a finished turn.
    assert "--no-prefill-assistant" in ROLE_SPECS[WorkerRole.CHAT].extra_args


def test_build_argv_chat_launches_without_assistant_prefill() -> None:
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
    )
    assert "--no-prefill-assistant" in argv


@pytest.mark.parametrize(
    ("reranker_type", "arch", "expected"),
    [
        (RerankerType.AUTO, "qwen3", RerankMode.LLM),
        (RerankerType.AUTO, "qwen2", RerankMode.LLM),
        (RerankerType.AUTO, "llama", RerankMode.LLM),
        (RerankerType.AUTO, "bert", RerankMode.CROSS_ENCODER),
        (RerankerType.AUTO, "xlm-roberta", RerankMode.CROSS_ENCODER),
        (RerankerType.AUTO, "nomic-bert", RerankMode.CROSS_ENCODER),
        (RerankerType.AUTO, None, RerankMode.CROSS_ENCODER),
        (RerankerType.AUTO, "totally-unknown-arch", RerankMode.CROSS_ENCODER),
        (RerankerType.CROSS_ENCODER, "qwen3", RerankMode.CROSS_ENCODER),
        (RerankerType.LLM, "bert", RerankMode.LLM),
    ],
)
def test_resolve_rerank_mode(reranker_type, arch, expected) -> None:
    assert resolve_rerank_mode(reranker_type, arch) is expected


def test_rerank_spec_selects_by_mode() -> None:
    assert rerank_spec(RerankMode.CROSS_ENCODER, None) is ROLE_SPECS[WorkerRole.RERANK]
    assert rerank_spec(RerankMode.LLM, None) is LLM_RERANK_SPEC


def test_a_cross_encoder_launch_sets_the_pair_flags_of_its_model_file() -> None:
    meta = {"tokenizer_model": "t5", "bos_token_id": "0", "eos_token_id": "2"}
    spec = rerank_spec(RerankMode.CROSS_ENCODER, meta)
    assert spec.extra_args == (
        "--embeddings",
        "--pooling",
        "rank",
        "--override-kv",
        "tokenizer.ggml.add_bos_token=bool:true",
        "--override-kv",
        "tokenizer.ggml.add_eos_token=bool:true",
        "--override-kv",
        "tokenizer.ggml.add_sep_token=bool:true",
    )
    assert rerank_spec(RerankMode.LLM, meta) is LLM_RERANK_SPEC


def test_llm_rerank_spec_is_generative_chat() -> None:
    assert LLM_RERANK_SPEC.role is WorkerRole.RERANK
    assert LLM_RERANK_SPEC.endpoint_path == "/v1/chat/completions"
    assert LLM_RERANK_SPEC.extra_args == ("--jinja",)


def test_embed_spec_encoder_arch_uses_plain_spec() -> None:
    # No declared pooling + a non-decoder arch keeps the GGUF's own mean/cls (no flag).
    assert embed_spec({"architecture": "bert"}) is ROLE_SPECS[WorkerRole.EMBED]


def test_embed_spec_without_metadata_is_plain() -> None:
    assert embed_spec(None) is ROLE_SPECS[WorkerRole.EMBED]


def test_embed_spec_decoder_arch_forces_last_token_pooling() -> None:
    spec = embed_spec({"architecture": "qwen3"})
    assert spec.extra_args == ("--embeddings", "--pooling", "last")


@pytest.mark.parametrize(
    ("pooling_type", "expected"),
    [("1", "mean"), ("2", "cls"), ("3", "last"), ("4", "rank")],
)
def test_embed_spec_honors_declared_pooling_type(pooling_type, expected) -> None:
    # A declared GGUF pooling_type wins, even over a decoder arch's default.
    meta = {"architecture": "qwen3", "pooling_type": pooling_type}
    assert embed_spec(meta).extra_args == ("--embeddings", "--pooling", expected)


def test_embed_spec_declared_none_falls_through_to_arch() -> None:
    # pooling_type 0 (NONE) is the unset default: a decoder arch still gets last,
    assert embed_spec({"architecture": "qwen3", "pooling_type": "0"}).extra_args == (
        "--embeddings",
        "--pooling",
        "last",
    )
    # and an encoder arch keeps the plain spec.
    assert embed_spec({"architecture": "bert", "pooling_type": "0"}) is ROLE_SPECS[WorkerRole.EMBED]
    assert LLM_RERANK_SPEC.server_capable is True


_HELP_NO_MMAP = "--mmap, --no-mmap                       whether to memory-map model\n"
_HELP_LOAD_MODE = "-lm,   --load-mode MODE                 model loading mode (default: auto)\n"
_HELP_PROSE = "-ngl,  --n-gpu-layers N                  slower than --no-mmap; see --load-mode\n"


def _argv_with_help(monkeypatch, help_text: str | None, *, no_mmap: bool = True) -> list[str]:
    """A chat argv built against a binary whose ``--help`` prints *help_text* (None: cannot run)."""

    def _run(*_a, **_k):
        if help_text is None:
            raise OSError("no such file")
        return SimpleNamespace(stdout=help_text, stderr="")

    monkeypatch.setattr(binary_mod.subprocess, "run", _run)
    return build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
        no_mmap=no_mmap,
    )


def _mmap_tokens(argv: list[str]) -> list[str]:
    return [t for t in argv if t in ("--no-mmap", "--load-mode", "none")]


@pytest.mark.parametrize(
    ("help_text", "expected"),
    [
        (_HELP_LOAD_MODE, ["--load-mode", "none"]),
        (_HELP_NO_MMAP, ["--no-mmap"]),
        (_HELP_NO_MMAP + _HELP_LOAD_MODE, ["--load-mode", "none"]),
        (_HELP_PROSE, []),
        ("", []),
        (None, []),
    ],
    ids=["load-mode", "no-mmap", "both-prefers-load-mode", "prose-only", "empty", "cannot-run"],
)
def test_build_argv_no_mmap_sends_the_flag_the_binary_lists(
    monkeypatch, help_text: str | None, expected: list[str]
) -> None:
    assert _mmap_tokens(_argv_with_help(monkeypatch, help_text)) == expected


def test_build_argv_no_mmap_reads_help_on_stderr(monkeypatch) -> None:
    monkeypatch.setattr(
        binary_mod.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(stdout="", stderr=_HELP_LOAD_MODE),
    )
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
        no_mmap=True,
    )
    assert _mmap_tokens(argv) == ["--load-mode", "none"]


def _reaches_llama_argv(adapter) -> bool:
    """Whether the adapter's module uses the shared argv builder, directly or through LLAMA."""
    module_values = vars(sys.modules[type(adapter).__module__]).values()
    return any(v is build_server_argv or v is LLAMA for v in module_values)


_LLAMA_ARGV_ADAPTERS = {n: a for n, a in ADAPTERS.items() if _reaches_llama_argv(a)}


@pytest.mark.parametrize(
    "adapter", list(_LLAMA_ARGV_ADAPTERS.values()), ids=[n.value for n in _LLAMA_ARGV_ADAPTERS]
)
def test_no_mmap_help_read_targets_the_launched_binary(monkeypatch, adapter) -> None:
    """With two builds side by side, an adapter's flag comes from the build its argv launches.

    Every adapter whose module uses the shared argv builder runs, so a new one is covered.
    Each must read help from the launched build and match its flag.
    """
    old_build, new_build = Path("/engines/old/llama-server"), Path("/engines/new/llama-server")
    helps = {old_build: _HELP_NO_MMAP, new_build: _HELP_LOAD_MODE}
    read: list[Path] = []

    def _run(cmd, *_a, **_k):
        read.append(Path(cmd[0]))
        return SimpleNamespace(stdout=helps[Path(cmd[0])], stderr="")

    monkeypatch.setattr(binary_mod.subprocess, "run", _run)
    for launched, tokens in (
        (old_build, ["--no-mmap"]),
        (new_build, ["--load-mode", "none"]),
    ):
        binary_mod._read_help.cache_clear()
        read.clear()
        request = LaunchRequest(
            binary=launched,
            model_path=Path("/models/chat.gguf"),
            devices=(0,),
            n_gpu_layers=-1,
            slots=1,
            ctx_per_slot=4096,
            no_mmap=True,
            target=RoleTarget.CPU,
        )
        argv = adapter.launch_argv(adapter.role_spec(WorkerRole.CHAT, None, None), request)
        assert read == [launched]
        assert str(launched) in argv
        assert _mmap_tokens(argv) == tokens


def test_build_argv_defaults_to_mmap(monkeypatch) -> None:
    argv = _argv_with_help(monkeypatch, _HELP_NO_MMAP + _HELP_LOAD_MODE, no_mmap=False)
    assert _mmap_tokens(argv) == []


def _chat_argv(**kwargs) -> list[str]:
    """A chat command line with the offload knobs under test applied."""
    return build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=4,
        ctx_per_slot=4096,
        **kwargs,
    )


def test_build_argv_has_no_expert_offload_by_default() -> None:
    argv = _chat_argv()
    assert "--override-tensor" not in argv


def test_build_argv_keeps_the_offloaded_experts_in_system_memory() -> None:
    patterns = expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=True, n_cpu_moe=None)
    argv = _chat_argv(expert_offload=patterns)
    assert argv[argv.index("--override-tensor") + 1] == override_tensor_value(patterns)
    assert "--cpu-moe" not in argv
    assert "--n-cpu-moe" not in argv


def test_build_argv_and_the_estimator_name_the_same_tensors(monkeypatch) -> None:
    from lilbee.providers.fleet import vram as vram_mod

    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    patterns = expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=False, n_cpu_moe=2)
    launch = _chat_argv(expert_offload=patterns)
    estimate = vram_mod.estimator_argv(
        "/m/m.gguf",
        ctx=4096,
        slots=1,
        gpu_layers=-1,
        flash_attn=True,
        kv_cache_type="q8_0",
        mmproj=None,
        tensor_split=(),
        batch_size=None,
        expert_offload=patterns,
    )
    assert patterns
    assert (
        launch[launch.index("--override-tensor") + 1]
        == estimate[estimate.index("--override-tensor") + 1]
    )


def test_build_argv_sends_one_fit_target_per_device_in_mib() -> None:
    argv = _chat_argv(fit_target_mib=(2458, 3482))
    assert argv[argv.index("--fit-target") + 1] == "2458,3482"


def test_build_argv_leaves_the_fit_target_to_the_engine_by_default() -> None:
    assert "--fit-target" not in _chat_argv()


def test_build_argv_shares_one_kv_pool_capped_at_the_window_per_slot() -> None:
    # An explicit --parallel turns unified KV off unless it is asked for, and the
    # per-slot cap keeps one slot from taking the whole pool.
    argv = _chat_argv(kv_unified_per_slot=4096)
    assert "--kv-unified" in argv
    assert argv[argv.index("--kv-unified-per-slot") + 1] == "4096"
    assert argv[argv.index("--parallel") + 1] == "4"
    assert argv[argv.index("--ctx-size") + 1] == "16384"


def test_build_argv_keeps_per_slot_kv_by_default() -> None:
    argv = _chat_argv()
    assert "--kv-unified" not in argv
    assert "--kv-unified-per-slot" not in argv


_EXPERT_TENSORS = (
    "blk.0.ffn_up_exps.weight",
    "blk.0.moe_custom_experts.weight",
    "blk.1.ffn_up_exps.weight",
    "blk.2.ffn_up_exps.weight",
    "blk.2.ffn_down_exps.weight",
    "expert_bank.weight",
)


def _selected(patterns: tuple[str, ...], names: tuple[str, ...]) -> set[str]:
    return {n for n in names if any(re.search(p, n) for p in patterns)}


def test_expert_offload_patterns_empty_when_not_configured() -> None:
    assert expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=False, n_cpu_moe=None) == ()


def test_expert_offload_patterns_blanket_covers_exactly_the_declared_tensors() -> None:
    patterns = expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=True, n_cpu_moe=None)
    other = ("blk.0.ffn_up_shexp.weight", "blk.0.ffn_gate_inp.weight", "blk.10.expert_bank.weight")
    assert _selected(patterns, _EXPERT_TENSORS + other) == set(_EXPERT_TENSORS)


def test_expert_offload_patterns_blanket_matches_only_the_blocks_that_declare_a_tensor() -> None:
    # The same suffix is a routed expert in block 0 and another tensor in block 1.
    experts = ("blk.0.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight")
    elsewhere = ("blk.1.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight")
    patterns = expert_offload_patterns(experts, cpu_moe=True, n_cpu_moe=None)
    assert _selected(patterns, experts + elsewhere) == set(experts)


def test_expert_offload_patterns_match_whole_names_only() -> None:
    # A longer name that contains an expert name is another tensor and stays put.
    experts = ("blk.0.ffn_up_exps.weight", "expert_bank.weight")
    longer = (
        "blk.0.ffn_up_exps.weight.bias",
        "pre.blk.0.ffn_up_exps.weight",
        "expert_bank.weight.scale",
        "x.expert_bank.weight",
    )
    for kwargs in ({"cpu_moe": True, "n_cpu_moe": None}, {"cpu_moe": False, "n_cpu_moe": 1}):
        patterns = expert_offload_patterns(experts, **kwargs)
        assert _selected(patterns, experts + longer) <= set(experts)
        assert "blk.0.ffn_up_exps.weight" in _selected(patterns, experts + longer)


def test_expert_offload_patterns_blanket_groups_blocks_with_the_same_tensors() -> None:
    names = tuple(f"blk.{b}.ffn_up_exps.weight" for b in range(40))
    patterns = expert_offload_patterns(names, cpu_moe=True, n_cpu_moe=None)
    assert len(patterns) == 1
    assert _selected(patterns, (*names, "blk.40.ffn_up_exps.weight")) == set(names)


def test_expert_offload_patterns_blanket_without_block_tensors() -> None:
    patterns = expert_offload_patterns(("expert_bank.weight",), cpu_moe=True, n_cpu_moe=None)
    assert patterns == (r"^expert_bank\.weight$",)


def test_expert_offload_patterns_are_per_block_for_a_layer_count() -> None:
    patterns = expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=False, n_cpu_moe=2)
    assert len(patterns) == 2
    assert _selected(patterns[:1], _EXPERT_TENSORS) == {
        "blk.0.ffn_up_exps.weight",
        "blk.0.moe_custom_experts.weight",
    }
    assert _selected(patterns[1:], _EXPERT_TENSORS) == {"blk.1.ffn_up_exps.weight"}


def test_expert_offload_patterns_layer_count_skips_blocks_without_experts() -> None:
    patterns = expert_offload_patterns(("blk.3.ffn_up_exps.weight",), cpu_moe=False, n_cpu_moe=9)
    assert patterns == (r"^blk\.3\.(?:ffn_up_exps\.weight)$",)


def test_expert_offload_patterns_layer_count_wins() -> None:
    patterns = expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=True, n_cpu_moe=1)
    assert _selected(patterns, _EXPERT_TENSORS) == {
        "blk.0.ffn_up_exps.weight",
        "blk.0.moe_custom_experts.weight",
    }


def test_expert_offload_patterns_compile_as_regexes() -> None:
    # gguf-parser compiles these with Go's RE2; a pattern that only parses in
    # Python would break it.
    patterns = expert_offload_patterns(_EXPERT_TENSORS, cpu_moe=False, n_cpu_moe=3)
    assert patterns
    for pattern in patterns:
        re.compile(pattern)


def test_build_argv_emits_the_device_names_it_is_given() -> None:
    """Vulkan and SYCL pin by name, in the space --list-devices printed them."""
    argv = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.CHAT],
        model_path=Path("/models/chat.gguf"),
        devices=(0, 2),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
        device_names=("Vulkan0", "Vulkan2"),
    )
    assert argv[argv.index("--device") + 1] == "Vulkan0,Vulkan2"


def _help_listing(flags, *, indent: str = "") -> str:
    # The wording names the types of --spec-type, which the argv builder checks as well.
    return (
        "\n".join(f"{indent}{flag} X    what it does: ngram-simple, none" for flag in flags) + "\n"
    )


def _every_optional_flag_argv(monkeypatch, help_text: str | None) -> list[str]:
    """A chat argv that carries every optional flag, built against a binary printing *help_text*."""

    def _run(*_a, **_k):
        if help_text is None:
            raise OSError("no such file")
        return SimpleNamespace(stdout=help_text, stderr="")

    binary_mod._read_help.cache_clear()
    monkeypatch.setattr(binary_mod.subprocess, "run", _run)
    monkeypatch.setattr(adapters, "engine_thread_count", lambda: 4)
    spec = replace(
        ROLE_SPECS[WorkerRole.CHAT],
        extra_args=(*ROLE_SPECS[WorkerRole.CHAT].extra_args, "--pooling", "rank"),
    )
    return build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=spec,
        model_path=Path("/models/chat.gguf"),
        devices=(0, 1),
        device_names=("CUDA0", "CUDA1"),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=4096,
        tensor_split=(1, 1),
        mmproj=Path("/models/mmproj.gguf"),
        flash_attn="on",
        cache_type="q8_0",
        batch_size=512,
        expert_offload=("exps_a",),
        kv_unified_per_slot=4096,
        cache_ram_mib=1024,
        ctx_checkpoints=4,
        moe_cache_mib=512,
        cache_reuse=256,
        spec_type="ngram-simple",
    )


_OPTIONAL = sorted(adapters._OPTIONAL_FLAGS)
_ALWAYS_WRITTEN = [
    "--embeddings",
    "--fit-target",
    "--kv-unified-per-slot",
]


# Literal argv, written by hand from the engine's flag grammar: each flag and its values
# leave together. They do not read the width from the flag table under test.
def _argv(text: str) -> list[str]:
    # A path token renders with the platform separator (backslash on Windows), as str(Path) does.
    return [str(Path(token)) if token.startswith("/") else token for token in text.split()]


_MESSAGE = [
    "--reasoning-budget-message",
    " I reached the reasoning limit, so I give the final answer now.",
]


def _with_message(argv: list[str]) -> list[str]:
    at = argv.index("--pooling") if "--pooling" in argv else len(argv)
    return argv[:at] + _MESSAGE + argv[at:]


_FULL_ARGV = _argv(
    "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 --n-gpu-layers "
    "-1 --parallel 1 --cont-batching --ctx-size 4096 --threads 4 --flash-attn on "
    "--cache-type-k q8_0 --cache-type-v q8_0 --batch-size 512 --ubatch-size 512 "
    "--mmproj /models/mmproj.gguf --device CUDA0,CUDA1 --tensor-split 1,1 "
    "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
    "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
    "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
)
_ARGV_WITHOUT = {
    "--device": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 512 "
        "--ubatch-size 512 --mmproj /models/mmproj.gguf --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--tensor-split": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 512 "
        "--ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--flash-attn": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 512 --ubatch-size "
        "512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--cache-type-k": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-v q8_0 --batch-size 512 --ubatch-size 512 "
        "--mmproj /models/mmproj.gguf --device CUDA0,CUDA1 --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--cache-type-v": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --batch-size 512 --ubatch-size 512 "
        "--mmproj /models/mmproj.gguf --device CUDA0,CUDA1 --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--batch-size": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --ubatch-size "
        "512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--ubatch-size": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--mmproj": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --device CUDA0,CUDA1 --tensor-split 1,1 "
        "--override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--override-tensor": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift --jinja "
        "--reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--threads": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 "
        "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 512 "
        "--ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 "
        "--no-context-shift --jinja --reasoning-format deepseek --no-prefill-assistant --pooling "
        "rank"
    ),
    "--jinja": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 "
        "--no-context-shift --reasoning-format deepseek --no-prefill-assistant "
        "--pooling rank"
    ),
    "--reasoning-format": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 "
        "--no-context-shift --jinja --no-prefill-assistant --pooling rank"
    ),
    "--no-prefill-assistant": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 "
        "--no-context-shift --jinja --reasoning-format deepseek --pooling rank"
    ),
    "--pooling": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 "
        "--no-context-shift --jinja --reasoning-format deepseek --no-prefill-assistant"
    ),
    "--kv-unified": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 --no-context-shift "
        "--jinja --reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--no-context-shift": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --cache-ram 1024 "
        "--jinja --reasoning-format deepseek --no-prefill-assistant --pooling rank"
    ),
    "--ctx-checkpoints": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--cache-ram 1024 --no-context-shift --jinja --reasoning-format deepseek "
        "--no-prefill-assistant --pooling rank"
    ),
    "--cache-ram": _argv(
        "/bin/llama-server --model /models/chat.gguf --host 127.0.0.1 "
        "--n-gpu-layers -1 --parallel 1 --cont-batching --ctx-size 4096 --threads "
        "4 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size "
        "512 --ubatch-size 512 --mmproj /models/mmproj.gguf --device CUDA0,CUDA1 "
        "--tensor-split 1,1 --override-tensor exps_a=CPU --kv-unified --kv-unified-per-slot 4096 "
        "--ctx-checkpoints 4 --no-context-shift --jinja --reasoning-format deepseek "
        "--no-prefill-assistant --pooling rank"
    ),
}

# The stream heartbeat comes before the three flags that end every argv. A build that does not
# list it gets the argv the rows above spell out; a build that lists it gets the same tokens
# and the two below.
_PING = ["--sse-ping-interval", "30"]
# The n-gram drafting flag follows the heartbeat.
_SPEC = ["--spec-type", "ngram-simple"]
# The expert cache, the prompt reuse chunk and the web page switch follow the heartbeat, in
# this order. Each row that omits one of them leaves out its tokens and keeps the rest.
_TAILS = {
    "--moe-cache-mib": ["--moe-cache-mib", "512"],
    "--cache-reuse": ["--cache-reuse", "256"],
    "--no-webui": ["--no-webui"],
}


def _tail(without: str | None = None) -> list[str]:
    return [token for flag, tokens in _TAILS.items() if flag != without for token in tokens]


_ARGV_WITHOUT = {
    flag: _with_message(argv) + _PING + _SPEC + _tail() for flag, argv in _ARGV_WITHOUT.items()
}
_ARGV_WITHOUT["--reasoning-budget-message"] = _FULL_ARGV + _PING + _SPEC + _tail()
_FULL_ARGV = _with_message(_FULL_ARGV)
_ARGV_WITHOUT["--sse-ping-interval"] = _FULL_ARGV + _SPEC + _tail()
_ARGV_WITHOUT["--spec-type"] = _FULL_ARGV + _PING + _tail()
for _flag in _TAILS:
    _ARGV_WITHOUT[_flag] = _FULL_ARGV + _PING + _SPEC + _tail(_flag)
_FULL_ARGV = _FULL_ARGV + _PING + _SPEC + _tail()


def test_the_optional_flag_table_holds_24_flags() -> None:
    assert len(_OPTIONAL) == 24


def test_the_stream_heartbeat_is_written_every_thirty_seconds_when_the_help_lists_it(
    monkeypatch,
) -> None:
    """Without the flag, a user's LLAMA_ARG_SSE_PING_INTERVAL=-1 silences a long prefill."""
    argv = _every_optional_flag_argv(monkeypatch, _help_listing(_OPTIONAL + _ALWAYS_WRITTEN))
    start = argv.index("--sse-ping-interval")
    assert argv[start : start + 2] == ["--sse-ping-interval", "30"]
    assert argv.count("--sse-ping-interval") == 1


def test_a_build_without_the_stream_heartbeat_flag_launches_without_it_and_warns(
    monkeypatch, caplog
) -> None:
    listed = [f for f in _OPTIONAL + _ALWAYS_WRITTEN if f != "--sse-ping-interval"]
    with caplog.at_level("WARNING"):
        argv = _every_optional_flag_argv(monkeypatch, _help_listing(listed))
    assert "--sse-ping-interval" not in argv
    assert "30" not in argv
    assert any("does not list --sse-ping-interval" in r.getMessage() for r in caplog.records)


def test_a_build_whose_help_lacks_the_context_shift_flag_gets_the_argv_it_had_before(
    monkeypatch,
) -> None:
    """The base argv: the same tokens as the table row for a help without the flag."""
    listed = _help_listing([f for f in _OPTIONAL if f != "--no-context-shift"] + _ALWAYS_WRITTEN)
    argv = _every_optional_flag_argv(monkeypatch, listed)
    assert argv == _ARGV_WITHOUT["--no-context-shift"]
    assert "--no-context-shift" not in argv


def test_a_build_that_lists_the_context_shift_flag_gets_it_in_every_role(monkeypatch) -> None:
    listed = _help_listing(_OPTIONAL + _ALWAYS_WRITTEN)
    for role in WorkerRole:
        argv = _role_argv(monkeypatch, listed, ROLE_SPECS[role])
        assert argv.count("--no-context-shift") == 1, role


def test_the_literal_argv_table_names_every_optional_flag() -> None:
    assert sorted(_ARGV_WITHOUT) == _OPTIONAL


def test_a_build_that_lists_every_flag_gets_the_literal_full_argv(monkeypatch) -> None:
    listed = _help_listing(_OPTIONAL + _ALWAYS_WRITTEN)
    assert _every_optional_flag_argv(monkeypatch, listed) == _FULL_ARGV


@pytest.mark.parametrize("flag", _OPTIONAL)
def test_a_flag_the_build_does_not_list_is_dropped_with_its_value(
    monkeypatch, caplog, flag: str
) -> None:
    listed = [f for f in _OPTIONAL + _ALWAYS_WRITTEN if f != flag]
    with caplog.at_level("WARNING"):
        argv = _every_optional_flag_argv(monkeypatch, _help_listing(listed))
    assert argv == _ARGV_WITHOUT[flag]
    lines = [r.getMessage() for r in caplog.records if f"list {flag};" in r.getMessage()]
    assert len(lines) == 1
    assert adapters._OPTIONAL_FLAGS[flag].effect in lines[0]


def test_a_build_that_lists_every_flag_gets_the_full_argv(monkeypatch, caplog) -> None:
    full = _every_optional_flag_argv(monkeypatch, None)
    with caplog.at_level("WARNING"):
        argv = _every_optional_flag_argv(monkeypatch, _help_listing(_OPTIONAL + _ALWAYS_WRITTEN))
    assert argv == full
    assert not [r for r in caplog.records if "does not list" in r.getMessage()]


def test_option_lines_indented_as_in_ik_layout_count_as_listed(monkeypatch) -> None:
    full = _every_optional_flag_argv(monkeypatch, None)
    help_text = _help_listing(_OPTIONAL[:7], indent="  ") + _help_listing(
        _OPTIONAL[7:], indent="         "
    )
    assert _every_optional_flag_argv(monkeypatch, help_text) == full


def test_a_flag_quoted_in_a_description_does_not_count_as_listed(monkeypatch) -> None:
    help_text = _help_listing([f for f in _OPTIONAL if f != "--jinja"])
    help_text += "-x, --other X                 see --jinja for details\n"
    assert "--jinja" not in _every_optional_flag_argv(monkeypatch, help_text)


def test_placement_flags_are_dropped_when_the_help_lists_neither(monkeypatch) -> None:
    argv = _every_optional_flag_argv(monkeypatch, _help_listing(["--model"]))
    assert "--device" not in argv
    assert "--tensor-split" not in argv
    assert "CUDA0,CUDA1" not in argv


def test_the_embeddings_flag_is_written_whatever_the_help_says() -> None:
    embed = build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=ROLE_SPECS[WorkerRole.EMBED],
        model_path=Path("/models/embed.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=512,
    )
    assert "--embeddings" in embed


def test_a_build_with_no_help_text_keeps_every_flag_and_warns_once(monkeypatch, caplog) -> None:
    full = _every_optional_flag_argv(monkeypatch, None)
    with caplog.at_level("WARNING"):
        first = _every_optional_flag_argv(monkeypatch, "")
        second = _every_optional_flag_argv(monkeypatch, "")
    assert first == second == full
    blind = [r for r in caplog.records if "printed no --help text" in r.getMessage()]
    assert len(blind) == 1


def test_a_dropped_flag_is_logged_once_per_binary(monkeypatch, caplog) -> None:
    help_text = _help_listing([f for f in _OPTIONAL if f != "--jinja"])
    with caplog.at_level("WARNING"):
        _every_optional_flag_argv(monkeypatch, help_text)
        _every_optional_flag_argv(monkeypatch, help_text)
    lines = [r for r in caplog.records if "list --jinja;" in r.getMessage()]
    assert len(lines) == 1


_NO_POOLING_HELP = _help_listing(["--model", "--embeddings", "--jinja"])
_POOLING_HELP = _help_listing(["--model", "--embeddings", "--jinja", "--pooling"])


def _role_argv(monkeypatch, help_text: str, spec) -> list[str]:
    def _run(*_a, **_k):
        return SimpleNamespace(stdout=help_text, stderr="")

    binary_mod._read_help.cache_clear()
    monkeypatch.setattr(binary_mod.subprocess, "run", _run)
    return build_server_argv(
        binary=Path("/bin/llama-server"),
        spec=spec,
        model_path=Path("/models/m.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=512,
    )


def test_a_reranker_is_refused_on_a_build_that_lists_no_pooling_flag(monkeypatch) -> None:
    with pytest.raises(RankPoolingMissingError) as raised:
        _role_argv(monkeypatch, _NO_POOLING_HELP, ROLE_SPECS[WorkerRole.RERANK])
    assert raised.value.kind is ProviderErrorKind.BAD_REQUEST
    assert str(raised.value) == (
        f"The engine build {Path('/bin/llama-server')} does not list --pooling, so it cannot "
        "score rerank results. Install an engine build that lists --pooling, "
        "or use the LLM reranker type."
    )


def test_a_reranker_starts_on_a_build_that_lists_the_pooling_flag(monkeypatch) -> None:
    argv = _role_argv(monkeypatch, _POOLING_HELP, ROLE_SPECS[WorkerRole.RERANK])
    assert argv[-2:] == ["--pooling", "rank"]


def test_a_reranker_on_a_build_with_no_help_text_is_not_judged(monkeypatch) -> None:
    argv = _role_argv(monkeypatch, "", ROLE_SPECS[WorkerRole.RERANK])
    assert argv[-5:] == ["--pooling", "rank", "--sse-ping-interval", "30", "--no-webui"]


@pytest.mark.parametrize(
    "spec",
    [
        ROLE_SPECS[WorkerRole.CHAT],
        ROLE_SPECS[WorkerRole.EMBED],
        embed_spec({"architecture": "qwen3"}),
        LLM_RERANK_SPEC,
    ],
    ids=["chat", "embed", "embed-last-pooling", "llm-rerank"],
)
def test_other_loads_still_start_on_a_build_that_lists_no_pooling_flag(monkeypatch, spec) -> None:
    argv = _role_argv(monkeypatch, _NO_POOLING_HELP, spec)
    assert "--pooling" not in argv
    assert "--model" in argv


def test_build_argv_sends_the_expert_cache_only_with_an_expert_offload() -> None:
    offloaded = _chat_argv(expert_offload=("exps_a",), moe_cache_mib=2048)
    assert offloaded[offloaded.index("--moe-cache-mib") + 1] == "2048"
    assert "--moe-cache-mib" not in _chat_argv(moe_cache_mib=2048)
    assert "--moe-cache-mib" not in _chat_argv(expert_offload=("exps_a",))


def test_build_argv_sends_the_prompt_reuse_chunk_when_given() -> None:
    argv = _chat_argv(cache_reuse=256)
    assert argv[argv.index("--cache-reuse") + 1] == "256"
    assert "--cache-reuse" not in _chat_argv()


def test_build_argv_sends_a_micro_batch_alone_and_a_batch_with_its_micro_batch() -> None:
    alone = _chat_argv(ubatch_size=1024)
    assert alone[alone.index("--ubatch-size") + 1] == "1024"
    assert "--batch-size" not in alone
    pooled = _chat_argv(batch_size=8192, ubatch_size=1024)
    assert pooled[pooled.index("--batch-size") + 1] == "8192"
    assert pooled[pooled.index("--ubatch-size") + 1] == "8192"
    assert "--ubatch-size" not in _chat_argv()


def test_build_argv_turns_the_web_page_off_for_every_role() -> None:
    for role in WorkerRole:
        argv = build_server_argv(
            binary=Path("/bin/llama-server"),
            spec=ROLE_SPECS[role],
            model_path=Path("/models/m.gguf"),
            devices=(0,),
            n_gpu_layers=-1,
            slots=1,
            ctx_per_slot=4096,
        )
        assert argv.count("--no-webui") == 1, role
