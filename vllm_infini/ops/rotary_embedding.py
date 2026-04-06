from __future__ import annotations

import infini.ops
import torch
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding


@CustomOp.register_oot(name="rotary_embedding")
class InfiniRotaryEmbedding(RotaryEmbedding):
    """Rotary position embedding backed by `infini.ops.rotary_embedding`."""

    def forward_oot(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        stream = torch.npu.current_stream().npu_stream

        # Ensure the cos/sin cache is on the same device as the inputs.
        cos_sin_cache = self.cos_sin_cache.to(query.device, non_blocking=True)

        query_out = torch.empty_like(query)
        key_out = torch.empty_like(key) if key is not None else None

        infini.ops.rotary_embedding(
            positions,
            query,
            key,
            cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            self.is_neox_style,
            query_out,
            key_out,
            stream=stream,
        )

        return query_out, key_out
