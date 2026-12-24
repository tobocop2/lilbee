"""What lilbee reads to decide why an engine died.

Two ways to get this wrong: look at the wrong end of the log, or match a line
that is not a death at all. Both make the recovery loop act on fiction.
"""

from __future__ import annotations

import pytest

from lilbee.providers.base import ProviderErrorKind
from lilbee.providers.fleet.client import _UPSTREAM_LOG_TAIL_CHARS, classify_upstream_death


class TestTheTailIsActuallyTheTail:
    def test_a_log_larger_than_one_chunk_still_yields_its_last_line(self, monkeypatch) -> None:
        # llama-swap replays a model's whole ring in one write and its ring is
        # 100KB, while httpx hands over at most 64KB per chunk. Stopping at the
        # first chunk returns the head of a warm model's log, and the fatal line
        # is always the last one.
        import lilbee.providers.fleet.client as client_mod

        fatal = "ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory"
        body = ("routine chatter\n" * 8000) + fatal

        class _Stream:
            def iter_text(self):
                for i in range(0, len(body), 65536):
                    yield body[i : i + 65536]

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        monkeypatch.setattr(client_mod.httpx, "stream", lambda *_a, **_k: _Stream())
        tail = client_mod._fetch_log_tail("http://127.0.0.1:1/logs/x", {})
        assert fatal in tail
        assert len(tail) <= _UPSTREAM_LOG_TAIL_CHARS


class TestAWarningIsNotADeath:
    def test_the_vulkan_pinned_memory_warning_is_not_capacity(self) -> None:
        # Non-fatal, and the engine falls back to unpinned and keeps working.
        tail = (
            "WARNING: failed to allocate 256.00 MB of pinned memory\n"
            "ggml_vulkan: unsupported op, aborting\n"
        )
        assert classify_upstream_death(tail) is not ProviderErrorKind.CAPACITY

    def test_a_real_allocation_failure_beside_a_warning_still_counts(self) -> None:
        tail = (
            "WARNING: failed to allocate 256.00 MB of pinned memory\n"
            "llama_init_from_model: failed to allocate compute buffers\n"
        )
        assert classify_upstream_death(tail) is ProviderErrorKind.CAPACITY


class TestBackendsThatWordItTheirOwnWay:
    def test_a_sycl_device_allocation_failure_counts(self) -> None:
        tail = (
            "Native API failed. Native API returns: "
            "UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY\nException caught at file:ggml-sycl.cpp\n"
        )
        assert classify_upstream_death(tail) is ProviderErrorKind.CAPACITY

    def test_a_sycl_resource_exhaustion_counts(self) -> None:
        tail = "PI_ERROR_OUT_OF_RESOURCES\nException caught at file:ggml-sycl.cpp, line:432\n"
        assert classify_upstream_death(tail) is ProviderErrorKind.CAPACITY


class TestAMissingEngineProgram:
    @pytest.mark.parametrize(
        "tail",
        [
            'exec: "llama-server": executable file not found in $PATH',
            "fork/exec /opt/engine/llama-server: no such file or directory",
            "sh: 1: /opt/engine/llama-server: not found",
            "bash: line 1: /opt/engine/llama-server: No such file or directory",
            "bash: llama-server: command not found",
            'exec: "C:\\\\engine\\\\llama-server.exe": file does not exist',
        ],
    )
    def test_each_launcher_wording_is_a_missing_engine(self, tail: str) -> None:
        assert classify_upstream_death(tail) is ProviderErrorKind.ENGINE_MISSING

    def test_a_missing_model_file_is_not_a_missing_engine(self) -> None:
        # The engine ran and could not open its model: the program is there.
        tail = (
            "gguf_init_from_file: failed to open GGUF file '/m/x.gguf' (No such file or directory)"
        )
        assert classify_upstream_death(tail) is not ProviderErrorKind.ENGINE_MISSING

    def test_a_cause_the_engine_printed_wins_over_an_exec_error(self) -> None:
        # A tail can span an attempt that found no program and a later one that ran
        # out of memory. The memory shortfall is what a retry has to fix.
        tail = (
            "fork/exec /opt/engine/llama-server: no such file or directory\n"
            "ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory"
        )
        assert classify_upstream_death(tail) is ProviderErrorKind.CAPACITY


# The fatal lines of the engine on macOS 14, where Metal hands the process no device.
_NO_COMMAND_QUEUE_LOG = (
    "E ggml_metal_init: error: failed to create command queue\n"
    "E ggml_backend_metal_device_init_backend: error: failed to allocate context\n"
    "E llama_init_from_model: failed to initialize the context: failed to initialize  backend\n"
    "E common_fit_params: encountered an error while trying to fit params to free device "
    "memory: failed to create llama_context from model\n"
    "E srv    load_model: failed to create_context with model '/models/blobs/2e8040ce'\n"
    "E srv  server_run_i: exiting due to model loading error\n"
)


class TestAGpuThatDidNotStart:
    def test_no_command_queue_is_a_gpu_start_failure(self) -> None:
        kind = classify_upstream_death(_NO_COMMAND_QUEUE_LOG)
        assert kind is ProviderErrorKind.GPU_START_FAILED

    @pytest.mark.parametrize(
        "line",
        [
            "ggml_backend_metal_device_init_backend: error: failed to allocate context",
            "ggml_backend_sycl_device_init: error: failed to allocate context",
            "ggml_backend_openvino_init: failed to allocate runtime context",
        ],
    )
    def test_a_context_that_was_not_made_is_not_out_of_memory(self, line: str) -> None:
        assert classify_upstream_death(line) is None


class TestEachEngineAllocationFailureIsOutOfMemory:
    @pytest.mark.parametrize(
        "line",
        [
            "ggml_metal_buffer_type_alloc_buffer: failed to allocate Metal buffer of 8 bytes",
            "ggml_metal_buffer_init: error: failed to allocate buffer, size =  4096.00 MiB",
            "ggml_gallocr_reserve_n: failed to allocate Vulkan0 buffer of size 1024",
            "llama_init_from_model: failed to allocate compute pp buffers",
            "llama_init_from_model: failed to allocate output buffer of size 3.00 MiB",
            "ggml_aligned_malloc: failed to allocate 2048.00 MB",
            "ggml_opencl: failed to allocate 512.00 MiB (err=-4). ",
            "ggml_openvino: failed to allocate 4096 bytes",
            "llama_model_load: error loading model: failed to allocate buffer for kv cache",
            "failed to allocate a 1048576-byte staging buffer",
            "ggml_backend_sched_alloc_splits: failed to allocate graph",
            "mtmd_context: failed to allocate the encoder state",
            "srv  alloc: failed to allocate memory for prompt cache state: bad_alloc",
        ],
    )
    def test_the_line_counts(self, line: str) -> None:
        assert classify_upstream_death(line) is ProviderErrorKind.CAPACITY
