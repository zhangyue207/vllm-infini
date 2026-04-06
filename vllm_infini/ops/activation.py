from __future__ import annotations

import infini.ops
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.activation import SiluAndMul


@CustomOp.register_oot(name="silu_and_mul")
class InfiniSiluAndMul(SiluAndMul):
    """SwiGLU activation backed by `infini.ops.swiglu`.

    vLLM packs gate and up projections into a single `[T, 2*D]` tensor where
    the gate is in the first half and the up projection in the second half.
    `infini.ops.swiglu(input, gate, out)` computes `input * silu(gate)`.
    """

    def forward_oot(self, x: torch.Tensor) -> torch.Tensor:
        stream = torch.npu.current_stream().npu_stream
        d = x.shape[-1] // 2
        gate = x[..., :d].contiguous()
        up = x[..., d:].contiguous()
        out = torch.empty(*x.shape[:-1], d, dtype=x.dtype, device=x.device)
        infini.ops.swiglu(up, gate, out, stream=stream)

        return out
