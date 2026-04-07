from __future__ import annotations

import infini.ops
import torch


def infini_unquantized_gemm(
    layer: torch.nn.Module,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Replace vLLM's default_unquantized_gemm with infini.ops.matmul.

    Computes F.linear(x, weight, bias) = x @ weight.T + bias using
    infini.ops.matmul with trans_b=True.  The transpose is handled inside
    the CANN kernel (via swapped strides in the aclTensor descriptor), so
    no weight.T.contiguous() copy is needed on the Python side.

    A per-layer output buffer is cached on the layer object to avoid
    torch.empty() allocation on every decode step.

    Args:
        layer:  the Linear module — used to cache the output buffer
        x:      input activations [..., in_features]
        weight: weight matrix [out_features, in_features]
        bias:   optional bias [out_features]

    Returns:
        output tensor [..., out_features]
    """
    stream = torch.npu.current_stream().npu_stream
    out_shape = (*x.shape[:-1], weight.shape[0])

    # Cache the output buffer only on the decode path (single-token batch).
    # During prefill or profiling, T > 1: allocate fresh and do NOT store on
    # the layer — keeping large prefill tensors as layer attributes holds all
    # layer outputs alive simultaneously, exhausting device memory.
    token_count = x.numel() // x.shape[-1]
    if token_count == 1:
        cached = getattr(layer, "_infini_out_buf", None)
        if cached is None or cached.shape != out_shape or cached.dtype != x.dtype:
            layer._infini_out_buf = torch.empty(
                out_shape, dtype=x.dtype, device=x.device
            )
        out = layer._infini_out_buf
    else:
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        # Release any stale large buffer that a previous profiling run may have
        # stored; decode will re-allocate a correctly-sized small buffer.
        if hasattr(layer, "_infini_out_buf"):
            del layer._infini_out_buf

    # Flatten to 2D for the kernel; restore shape via view after.
    x_2d = x.view(-1, x.shape[-1]) if x.dim() > 2 else x
    out_2d = out.view(-1, weight.shape[0]) if out.dim() > 2 else out

    infini.ops.matmul(x_2d, weight, out_2d, trans_a=False, trans_b=True,
                      stream=stream)

    if bias is not None:
        out.add_(bias)

    return out
