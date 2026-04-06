from __future__ import annotations

import infini.ops
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.layernorm import RMSNorm


@CustomOp.register_oot(name="rms_norm")
class InfiniRMSNorm(RMSNorm):
    """RMSNorm backed by `infini.ops.rms_norm`."""

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        stream = torch.npu.current_stream().npu_stream

        if residual is not None:
            # Fused residual-add + RMSNorm path.
            infini.ops.add(x, residual, residual, stream=stream)
            x = residual

        out = torch.empty_like(x)
        infini.ops.rms_norm(x, self.weight, self.variance_epsilon, out, stream=stream)

        if residual is not None:
            return out, residual

        return out
