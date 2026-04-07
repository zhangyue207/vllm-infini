from __future__ import annotations

from typing import TYPE_CHECKING

import infini.ops
import torch
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl, AttentionLayer
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from vllm_infini.attention.metadata import InfiniAttentionMetadata, InfiniAttentionMetadataBuilder

if TYPE_CHECKING:
    pass


@register_backend(AttentionBackendEnum.CUSTOM, "INFINI")
class InfiniAttentionBackend(AttentionBackend):
    """vLLM attention backend backed by InfiniOps flash_attention."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = True

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type[InfiniAttentionImpl]:
        return InfiniAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[InfiniAttentionMetadataBuilder]:
        return InfiniAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        # Layout: [2, num_blocks, block_size, num_kv_heads, head_size]
        # Index 0 = key cache, index 1 = value cache.
        return (2, num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def swap_blocks(
        src_kv_cache: list[torch.Tensor],
        dst_kv_cache: list[torch.Tensor],
        src_to_dst: torch.Tensor,
    ) -> None:
        src_indices = src_to_dst[:, 0]
        dst_indices = src_to_dst[:, 1]

        for src, dst in zip(src_kv_cache, dst_kv_cache):
            dst[0][dst_indices] = src[0][src_indices]
            dst[1][dst_indices] = src[1][src_indices]

    @staticmethod
    def copy_blocks(
        kv_caches: list[torch.Tensor],
        src_to_dsts: torch.Tensor,
    ) -> None:
        src_indices = src_to_dsts[:, 0]
        dst_indices = src_to_dsts[:, 1]

        for kv_cache in kv_caches:
            kv_cache[0][dst_indices] = kv_cache[0][src_indices]
            kv_cache[1][dst_indices] = kv_cache[1][src_indices]

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [128]


class InfiniAttentionImpl(AttentionImpl):
    """Attention implementation using `infini.ops.flash_attention`."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes=None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = "decoder",
        kv_sharing_target_layer_name: str | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.sliding_window = sliding_window
        # Cache cu_q tensors for decode path to avoid per-step NPU allocations.
        # Keys are batch sizes; values are [0, 1, …, B] tensors on the NPU.
        self._cu_q_cache: dict[int, torch.Tensor] = {}

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: InfiniAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run attention with optional KV cache update.

        Args:
            query:  [num_tokens, num_heads * head_size]
            key:    [num_tokens, num_kv_heads * head_size]
            value:  [num_tokens, num_kv_heads * head_size]
            kv_cache: [2, num_blocks, block_size, num_kv_heads, head_size]
        """
        num_tokens = query.shape[0]

        if attn_metadata is None:
            # Memory profiling run — skip computation, zero the output buffer.
            if output is None:
                output = torch.zeros(
                    num_tokens, self.num_heads * self.head_size,
                    dtype=query.dtype, device=query.device,
                )
            else:
                output.fill_(0)

            return output

        stream = torch.npu.current_stream().npu_stream

        # Reshape flat [T, N*D] → 3D [T, N, D].
        q = query.view(num_tokens, self.num_heads, self.head_size)
        k = key.view(num_tokens, self.num_kv_heads, self.head_size)
        v = value.view(num_tokens, self.num_kv_heads, self.head_size)

        # Allocate output if not provided.
        if output is None:
            output = torch.empty_like(q)
        else:
            output = output.view(num_tokens, self.num_heads, self.head_size)

        # kv_cache layout: [2, num_blocks, block_size, num_kv_heads, head_size]
        # Write K and V into the paged cache in one call.
        infini.ops.reshape_and_cache(k, v, kv_cache, attn_metadata.slot_mapping, kv_cache, stream=stream)

        k_cache = kv_cache[0]  # [num_blocks, block_size, num_kv_heads, head_size]
        v_cache = kv_cache[1]

        block_size = k_cache.shape[1]
        window_left = self.sliding_window if self.sliding_window is not None else -1

        # --- Prefill path ---
        if attn_metadata.num_prefill_tokens > 0:
            p_start = attn_metadata.num_decode_tokens
            p_end = p_start + attn_metadata.num_prefill_tokens
            q_p = q[p_start:p_end]
            k_p = k[p_start:p_end]
            v_p = v[p_start:p_end]
            out_p = output[p_start:p_end]

            infini.ops.flash_attention(
                q_p, k_p, v_p,
                attn_metadata.cu_seqlens_q,
                attn_metadata.cu_seqlens_kv,
                None,  # no block table for prefill
                self.num_heads, self.num_kv_heads, self.head_size,
                self.scale, True, window_left, 0, 0,
                out_p,
                stream=stream,
            )

        # --- Decode path ---
        if attn_metadata.num_decode_tokens > 0:
            q_d = q[: attn_metadata.num_decode_tokens]
            out_d = output[: attn_metadata.num_decode_tokens]

            # For decode, build per-request cu_seqlens: [0, 1, …, B].
            # Each decode request contributes exactly 1 query token, so this
            # tensor is always a simple range. Cache it to avoid per-step NPU
            # allocation (32 layers × N decode steps = significant overhead).
            num_decodes = attn_metadata.num_decodes
            if num_decodes not in self._cu_q_cache:
                self._cu_q_cache[num_decodes] = torch.arange(
                    0, num_decodes + 1, dtype=torch.int64, device=query.device,
                )
            cu_q = self._cu_q_cache[num_decodes]

            infini.ops.flash_attention(
                q_d, k_cache, v_cache,
                cu_q,
                attn_metadata.seq_lens,   # cu_seqlens_kv for decode
                attn_metadata.block_table[: attn_metadata.num_decodes],
                self.num_heads, self.num_kv_heads, self.head_size,
                self.scale, False, window_left, 0, block_size,
                out_d,
                stream=stream,
            )

        return output.view(num_tokens, self.num_heads * self.head_size)
