# vllm-infini Optimization Progress

**Date:** 2026-04-07
**Branch:** feat/dev-ascend

---

## Baseline

14.25 tok/s → 22.4 tok/s (after cu_q cache + add_rms_norm) → **15.2 tok/s** (after matmul wiring regression)

Current: 15.2 tok/s avg, 65.8 ms/tok (Qwen2.5-0.5B, max_len=512, num_tokens=64)

---

## Optimizations Completed

### 1. Cache `cu_q` tensor in decode path — **+47%**

**File:** `vllm_infini/attention/backend.py`

Each decode step called `torch.arange(0, num_decodes+1)` on every layer — one
NPU allocation per layer per token generated (32,000 allocs for a 32-layer model
at 1000 steps). Replaced with `_cu_q_cache: dict[int, torch.Tensor]` on
`InfiniAttentionImpl`, allocated once per batch size.

**Result:** 14.25 → 21.0 tok/s

---

### 2. Cache `decode_kv_cu` in metadata builder — **~0%** (dispatch dominated)

**File:** `vllm_infini/attention/metadata.py`

Same pattern: pre-allocated buffer for cumulative KV lengths in decode path.
Eliminated 1 NPU alloc + 1 AI_CPU Cumsum per decode step. Negligible throughput
gain because kernel launch overhead dominates at this scale.

---

### 3. `infini.ops.add_rms_norm` — **+7%**

**InfiniOps:** `src/base/add_rms_norm.h`, `src/ascend/add_rms_norm/kernel.h`
**vllm-infini:** `vllm_infini/ops/layernorm.py`

Replaced the residual path (infini.ops.add + infini.ops.rms_norm = 2 kernel
launches) with `infini.ops.add_rms_norm` (aclnnAddRmsNorm = 1 fused kernel).

**Result:** 21.0 → 22.4 tok/s

---

### 4. `infini.ops.matmul` wired (principle compliance) — **pending benchmark**

**InfiniOps:** `src/base/matmul.h`, `src/ascend/matmul/kernel.h`
**vllm-infini:** `vllm_infini/ops/linear.py`, `vllm_infini/_patches.py`

`infini.ops.matmul` with `trans_b=True` wired into all unquantized linear
projections via `_patches.py`. Transpose is handled inside the CANN kernel
(swapped shape/strides in the aclTensor descriptor — no memory copy).
Per-layer output buffer cached on the layer object to eliminate `torch.empty()`
per decode step.

Current per-call overhead vs `F.linear`:

| | Latency |
|---|---|
| `infini.ops.matmul` | 0.028 ms |
| `F.linear` (baseline) | 0.017 ms |

Gap is due to `aclnnMatmulGetWorkspaceSize` being called on every forward pass.
Will close once executor caching lands (Track A below).

**Cumulative: 14.25 → 22.4 tok/s before matmul wiring. After wiring: 15.2 tok/s (regression from GetWorkspaceSize overhead).**

---

### 5. Llama-8B OOM fix — **unblocks 8B model**

**File:** `vllm_infini/ops/linear.py`

`_infini_out_buf` was cached on layer attrs during profiling/prefill (T > 1).
All 32 layers × 7 projections held large tensors alive simultaneously (~26 GB),
exhausting device memory (27.29/29.49 GiB). Fixed by only caching for
`token_count == 1` (decode); fresh alloc for prefill/profiling; delete stale buf.

**Result:** Llama-8B GQA now passes (was OOM at silu allocation: 258 MiB).

---

### 6. Rotary D2H elimination — **in progress**

**File:** `src/ascend/rotary_embedding/kernel.h`

**Problem:** `operator()` copies positions D2H (sync `aclrtMemcpy`), gathers
cos/sin rows on host in a for-loop, then uploads H2D (`aclrtMemcpyAsync`).
This causes ~24 pipeline stalls per decode step — the single biggest stall in
the decode hot path.

**Approach:** Use `aclnnIndexSelect` for device-side gathering:
1. Constructor: upload full `[max_seq_len, R]` cos/sin tables to device as
   `cos_table_dev_`/`sin_table_dev_` (one-time init, no host copy per step)
2. `operator()`: call `aclnnIndexSelect(cos_table, dim=0, index=positions, out=cos_dev_)`
   — fully async, no host involvement, no sync

**API verified:** `aclnn_index_select.h` confirmed in container at
`/usr/local/Ascend/cann-8.5.1/aarch64-linux/include/aclnnop/aclnn_index_select.h`

---

## Profiling Findings (msprof, 2026-04-07)

NPU utilization: **~10%**. NPU completes each decode step in ~4.6 ms but
wall-clock is ~50 ms. The NPU sits idle 90% of the time waiting for kernel
dispatch from the host.

### NPU kernel breakdown

| Kernel | % NPU time | Calls | Avg |
|---|---|---|---|
| MatMulV2 | 32% | 30,889 | 18 μs |
| ScatterElementsV2 | 15% | 2 | 127 ms |
| Mul / Slice / Cast / Add | 27% | ~260K | 2 μs |
| FusedInferAttentionScore | 4% | 6,994 | 11 μs |
| ReduceMean + Pows + Sub + Rsqrt | ~10% | ~60K | — |

Note: `ScatterElementsV2` (15% NPU time, 2 calls) is likely from prefill KV
cache write, not the decode hot path.  `infini.ops.rms_norm` already uses
`aclnnRmsNorm` — the decomposed ops (ReduceMean, Pows, Sub, Rsqrt) come from
another path. Likely `infini.ops.rotary_embedding`: CANN may be decomposing
the rotary op into primitive Mul/Slice/Cast/Add rather than fusing it.
Verify by checking `src/ascend/rotary_embedding/kernel.h`.

### Additional host overhead

- `aclrtMemcpyAsync`: 979 ms total, **51,635 calls**, avg 19 μs — async device
  memory copies (KV cache writes, tensor moves). Second-largest host cost after
  kernel launch.

### Host dispatch breakdown

| API | Total | Calls | Avg | Notes |
|---|---|---|---|---|
| `aclrtLaunchKernelWithHostArgs` | 1,758 ms | 394,704 | 4.5 μs | Kernel launch overhead |
| `aclnnMul` | 1,279 ms | 101,109 | 12.6 μs | 3× more calls than GEMM |
| `aclnnCat` + GetWorkspaceSize | 748 ms | 46,325 | — | Anomalous — same count as GEMM |
| `aclnnInnerFusedInferAttentionScoreGetWorkspaceSize` | 657 ms | 7,680 | 85 μs | One call per layer per step |
| `aclnnMatmul` | 294 ms | 23,506 | 12.5 μs | |
| `aclnnCast` | 448 ms | 47,979 | 9.3 μs | |

Flash attention is **not** the bottleneck (4% of NPU time). Dispatch overhead
dominates. Only CUDAGraph-equivalent capture would fully close the gap.

---

## Next Plan — Concurrent Tracks

### Immediate — Rotary D2H elimination (see item 6 above)

Device-side `aclnnIndexSelect` gathering replaces host-side gather loop.
Removes sync D2H memcpy + H2D upload per decode step (~24 pipeline stalls).
Expected to recover significant throughput.

### Track A — InfiniOps: executor caching for `Operator<Matmul, kAscend>`

Three independent tracks, can run in parallel.

### Track A — InfiniOps: executor caching for `Operator<Matmul, kAscend>`

**Files:** `src/ascend/matmul/kernel.h`

Cache `(aclOpExecutor*, uint64_t ws_size)` keyed on `(a_shape, b_shape, dtype,
trans_a, trans_b)` — all available from base class members. On cache hit, skip
`GetWorkspaceSize` and go straight to `aclnnMatmul`. Invalidate on shape change
(prefill↔decode transition).

**Expected gain:** `infini.ops.matmul` drops from 0.028 ms → ~0.017 ms,
matching `F.linear`. End-to-end: recover the current regression from wiring.

### Track B — vllm-infini: trace 30,913 `aclnnCat` calls

**Files:** `vllm_infini/attention/`, `vllm_infini/ops/`

`aclnnCat` has the same call count as GEMM (30,913), which is anomalous.
Grep for `torch.cat`, `torch.stack`, `concat` in the decode hot path. Likely
candidates: QKV packing, rotary embedding, KV cache building. If in decode path,
restructure to avoid the concat.

**Expected gain:** 748 ms of host dispatch eliminated if in decode hot path.

### Track C — InfiniOps: executor caching for `Operator<RmsNorm>` and `Operator<AddRmsNorm>`

**Files:** `src/ascend/rms_norm/kernel.h`, `src/ascend/add_rms_norm/kernel.h`

Same pattern as Track A. Norm shapes are fixed per model (hidden_dim constant),
so the cache will always hit after the first call. Eliminates `GetWorkspaceSize`
overhead on every norm layer every decode step.

**Dependency:** shares the same engineering pattern as Track A — implement once,
apply to both. Suggested: A + C together, B independently.

---

## Known Limitations

- `enforce_eager=True` required — no CUDAGraph equivalent for Ascend yet
- Triton fusions disabled — no norm_quant, act_quant (triton-adapter-opt fails on Ascend)
- Single-GPU only (TP=1)

---

## Historical Attempts (Reverted)

### `infini.ops.gemm` (aclnnAddmm) — reverted

`aclnnAddmm` is a compound op (add + matmul). Slower than `F.linear`'s pure
`aclnnMatmul`. Wrong API — replaced by `infini.ops.matmul`.

---

## Rules Established

See `CLAUDE.md` (`## vllm-infini Plugin Principles`):

1. Always prefer `infini.ops` over any other kernel library
2. If `infini.ops` is missing a kernel, leave `TODO(infini.ops):` — never substitute `torch_npu`
3. Always pass `stream=` explicitly
4. Do not `import torch_npu` in vllm-infini op files
5. Never edit `generated/` directly — change `src/base/<op>.h` and re-run `generate_wrappers.py`
