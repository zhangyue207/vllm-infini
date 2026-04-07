from __future__ import annotations

from dataclasses import dataclass

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionMetadata, AttentionMetadataBuilder, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec


@dataclass
class InfiniAttentionMetadata(AttentionMetadata):
    """Per-step attention metadata for the InfiniOps attention backend."""

    # --- Prefill ---
    # Cumulative query sequence lengths: [0, s0, s0+s1, ...], shape [B+1].
    cu_seqlens_q: torch.Tensor | None
    # Cumulative KV sequence lengths (= total context lengths), shape [B+1].
    cu_seqlens_kv: torch.Tensor | None

    # --- Decode ---
    # Paged block table: [num_reqs, max_blocks_per_req].
    block_table: torch.Tensor | None
    # Total KV length per request (prefill + prior tokens): [num_reqs].
    seq_lens: torch.Tensor | None

    # --- KV cache write ---
    # Slot index in the paged KV cache for each new token: [num_tokens].
    slot_mapping: torch.Tensor

    # --- Counts ---
    num_prefill_tokens: int
    num_decode_tokens: int
    num_prefills: int
    num_decodes: int


class InfiniAttentionMetadataBuilder(AttentionMetadataBuilder[InfiniAttentionMetadata]):
    """Converts `CommonAttentionMetadata` into `InfiniAttentionMetadata`."""

    # Reorder batch so that decode tokens come first; threshold = 1 means
    # every batch with at least one decode token will be reordered.
    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.block_size = kv_cache_spec.block_size
        # Cache decode KV cumulative-length buffers to avoid per-step NPU allocs.
        self._decode_kv_cu_cache: dict[int, torch.Tensor] = {}

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InfiniAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        slot_mapping = common_attn_metadata.slot_mapping[:num_actual_tokens]
        block_table = common_attn_metadata.block_table_tensor

        # CPU-side query start locations [0, l0, l0+l1, ...]
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]

        # Sequence lengths for each request (= total KV length).
        seq_lens = common_attn_metadata.seq_lens[:num_reqs]

        # Classify each request as prefill or decode based on query length.
        # With reorder_batch_threshold=1, decodes (query_len==1) are at the
        # front of the batch after reordering.
        query_lens = (query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]).tolist()
        num_decodes = sum(1 for q in query_lens if q == 1)
        num_prefills = num_reqs - num_decodes
        num_decode_tokens = num_decodes
        num_prefill_tokens = num_actual_tokens - num_decode_tokens

        # Build cu_seqlens for prefill requests (after decode tokens).
        if num_prefills > 0:
            prefill_lens = [q for q in query_lens if q > 1]
            prefill_cu = torch.zeros(num_prefills + 1, dtype=torch.int64, device=self.device)
            for i, l in enumerate(prefill_lens):
                prefill_cu[i + 1] = prefill_cu[i] + l
            cu_seqlens_q = prefill_cu

            kv_lens_for_prefill = seq_lens[num_decodes:]
            kv_cu = torch.zeros(num_prefills + 1, dtype=torch.int64, device=self.device)
            kv_cu[1:] = torch.cumsum(kv_lens_for_prefill, dim=0)
            cu_seqlens_kv = kv_cu
        else:
            cu_seqlens_q = None
            cu_seqlens_kv = None

        # Build decode cu_seqlens (one token per request).
        if num_decodes > 0:
            decode_kv_lens = seq_lens[:num_decodes]
            if num_decodes not in self._decode_kv_cu_cache:
                self._decode_kv_cu_cache[num_decodes] = torch.zeros(
                    num_decodes + 1, dtype=torch.int64, device=self.device
                )
            decode_kv_cu = self._decode_kv_cu_cache[num_decodes]
            decode_kv_cu[1:] = torch.cumsum(decode_kv_lens, dim=0)
        else:
            decode_kv_cu = None

        return InfiniAttentionMetadata(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            block_table=block_table,
            seq_lens=decode_kv_cu,
            slot_mapping=slot_mapping,
            num_prefill_tokens=num_prefill_tokens,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_decodes=num_decodes,
        )
