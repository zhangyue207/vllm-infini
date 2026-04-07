"""Patch torch.cuda and torch.accelerator to use torch.npu equivalents.

GPUModelRunner and MemorySnapshot are written against CUDA APIs.  On Ascend NPU
the ``torch.cuda`` namespace is not available (torch is compiled without CUDA),
so we remap the subset of calls that vLLM makes to their ``torch.npu``
counterparts.  The remapping is permanent for the lifetime of the process; it
is applied once from ``InfiniWorker.__init__``.
"""
from __future__ import annotations

import torch
import torch_npu  # noqa: F401 — registers torch.npu


def _npu_device(device: torch.types.Device | None) -> torch.device:
    if device is None:
        return torch.device(f"npu:{torch.npu.current_device()}")

    if isinstance(device, (str, int)):
        return torch.device(device)

    return device


def apply() -> None:
    """Apply all torch.cuda / torch.accelerator → torch.npu patches."""
    # --- torch.cuda patches (used by GPUModelRunner) ---
    torch.cuda.Stream = torch.npu.Stream
    torch.cuda.Event = torch.npu.Event
    torch.cuda.current_stream = torch.npu.current_stream
    torch.cuda.stream = torch.npu.stream
    torch.cuda.synchronize = torch.npu.synchronize
    torch.cuda.mem_get_info = torch.npu.mem_get_info

    # GPUModelRunner catches torch.cuda.OutOfMemoryError; NPU raises a plain
    # RuntimeError on OOM, so we alias to RuntimeError so the except clause
    # at least compiles without NameError.
    if not hasattr(torch.cuda, "OutOfMemoryError") or torch.cuda.OutOfMemoryError is None:
        torch.cuda.OutOfMemoryError = RuntimeError

    # --- torch.accelerator patches (used by MemorySnapshot) ---
    # torch.accelerator dispatches through PyTorch's DeviceAllocator interface
    # which torch_npu does not implement, so every call raises an internal
    # assert.  We replace the four functions that MemorySnapshot and
    # memory_profiling() call.

    def _memory_stats(device: torch.types.Device | None = None) -> dict:
        dev = _npu_device(device)
        return {
            "allocated_bytes.all.peak": torch.npu.max_memory_allocated(dev),
        }

    def _memory_reserved(device: torch.types.Device | None = None) -> int:
        return torch.npu.memory_reserved(_npu_device(device))

    def _reset_peak_memory_stats(device: torch.types.Device | None = None) -> None:
        torch.npu.reset_peak_memory_stats(_npu_device(device))

    def _empty_cache() -> None:
        torch.npu.empty_cache()

    torch.accelerator.memory_stats = _memory_stats
    torch.accelerator.memory_reserved = _memory_reserved
    torch.accelerator.reset_peak_memory_stats = _reset_peak_memory_stats
    torch.accelerator.empty_cache = _empty_cache

    # Route all unquantized linear projections through infini.ops.matmul.
    # trans_b=True is handled inside CANN via swapped strides in the aclTensor
    # descriptor — no weight.T.contiguous() copy needed on the Python side.
    # Output buffer is cached per layer to eliminate torch.empty() per step.
    # NOTE: currently ~0.028 ms vs F.linear ~0.017 ms due to per-call
    # GetWorkspaceSize overhead; will improve once executor caching lands in
    # Operator<Matmul, kAscend>.
    try:
        import vllm.model_executor.layers.utils as _linear_utils
        from vllm_infini.ops.linear import infini_unquantized_gemm
        _linear_utils.default_unquantized_gemm = infini_unquantized_gemm
    except ImportError:
        pass

    # The top-k/top-p Triton kernel cannot be compiled on Ascend (the
    # triton-adapter-opt tool returns exit code 1).  Force the PyTorch
    # fallback by masking HAS_TRITON in the sampler module.
    try:
        import vllm.v1.sample.ops.topk_topp_sampler as _sampler_mod
        _sampler_mod.HAS_TRITON = False
    except ImportError:
        pass
