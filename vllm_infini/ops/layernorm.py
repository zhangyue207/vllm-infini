from __future__ import annotations

import infini.ops
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.layernorm import RMSNorm


@CustomOp.register_oot(name="rms_norm")
class InfiniRMSNorm(RMSNorm):
    """RMSNorm backed by `infini.ops.rms_norm` / `infini.ops.add_rms_norm`.

    - Plain norm path:    infini.ops.rms_norm     (1 fused kernel)
    - Residual add path:  infini.ops.add_rms_norm  (1 fused kernel: add + norm)
    """

    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        stream = torch.npu.current_stream().npu_stream

        if residual is not None:
            out = torch.empty_like(x)
            # Fused add + RMSNorm in one kernel.
            # y_out = RmsNorm(x + residual), x_out = x + residual (updated residual).
            infini.ops.add_rms_norm(
                x, residual, self.weight, self.variance_epsilon, out, residual,
                stream=stream,
            )
            return out, residual

        out = torch.empty_like(x)
        infini.ops.rms_norm(x, self.weight, self.variance_epsilon, out, stream=stream)
        return out
