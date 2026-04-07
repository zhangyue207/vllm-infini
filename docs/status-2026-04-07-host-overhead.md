# NPU Idle Time Root Cause Analysis & Optimization Plan

**Date:** 2026-04-07
**Branch:** feat/dev-ascend
**Note:** msprof data is from 2026-04-06 (before add_rms_norm, matmul wiring, rotary D2H elimination). Fundamental patterns still apply.

---

## Summary

| Metric | Value |
|---|---|
| Host dispatch time | 18,986 ms |
| NPU compute time | 422 ms |
| **Host/NPU ratio** | **44.9x** |
| NPU utilization | ~2.2% |

The NPU sits idle 97.8% of the time waiting for the host to prepare and dispatch kernel launches.

---

## Root Cause Breakdown (from msprof)

| Category | Time | % of host | Calls | Avg |
|---|---|---|---|---|
| **`aclrtFree` / descriptor cleanup** | 13,176 ms | **69.4%** | 154,178 | 85 μs |
| Flash attention GetWorkspaceSize | 584 ms | 3.1% | 3,072 | 190 μs |
| PyTorch decomposed ops (Mul) | 455 ms | 2.4% | 40,821 | 11 μs |
| Node@launch overhead | 816 ms | 4.3% | 159,984 | 5.1 μs |
| aclrtMemcpyAsync | 495 ms | 2.6% | 20,672 | 24 μs |
| aclnnCast | 157 ms | 0.8% | 19,371 | 8 μs |
| aclnnCat + GetWS | 278 ms | 1.5% | 12,481 | 22 μs |
| aclnnAdd | 91 ms | 0.5% | 12,480 | 7 μs |
| aclnnMatmul | 101 ms | 0.5% | 9,490 | 11 μs |
| Decomposed RMSNorm (Mean+Pow+Sub+Rsqrt) | 217 ms | 1.1% | 25,350 | 8.6 μs |
| aclrtSynchronizeStream | 148 ms | 0.8% | 6,701 | 22 μs |
| Other | ~4,100 ms | 13.5% | — | — |

### Key insight: `Free` dominates (69.4%)

154,178 `aclrtFree` calls consume 13.2 seconds. Each operator call creates and destroys 3–7
`aclTensor` descriptors plus CANN internal temp allocations. For a 24-layer model running 130
decode steps:

- Matmul: 3 descriptors × 9,490 calls = 28,470 destroy
- Flash attention: 6+ descriptors × 3,072 calls = 18,432+ destroy
- Rotary: 7+ descriptors × 3,120 calls = 21,840+ destroy
- Norm: 4–6 descriptors × ~6,370 calls = 25,480+ destroy
- SwiGLU: 3 descriptors × 3,120 calls = 9,360 destroy

Each `aclDestroyTensor` + CANN cleanup = 15–85 μs. The cumulative destroy overhead across
all operators ≈ 100K+ descriptor lifetimes = 13 seconds of pure overhead.

### Secondary: PyTorch decomposed ops (from stale trace)

The 40K Mul/Cast/Cat/Add calls and 25K Mean/Pow/Sub/Rsqrt calls are from PyTorch's default
operator decomposition — **not** going through `infini.ops`. This trace was captured before
`add_rms_norm` and `rms_norm` were patched through `infini.ops`. The current code should
route these through `aclnnAddRmsNorm` / `aclnnRmsNorm` instead.

The Mul/Cast/Cat/Add cluster (40K calls) may still be partially present — these come from
paths not yet covered by `infini.ops` (e.g., intermediate tensor operations in vLLM's model
code that use plain PyTorch).

---

## Decode Step Cost Model (current, post-optimization)

Qwen2.5-0.5B, 24 layers, single decode token:

| Per-layer component | Calls/layer | Host overhead |
|---|---|---|
| `infini.ops.add_rms_norm` (residual norm) | 1 | 6 aclTensor create+destroy + GetWS |
| `infini.ops.add_rms_norm` (output norm) | 1 | same |
| `infini.ops.matmul` (qkv projection) | 3 | 3× (3 create+destroy + GetWS) |
| `infini.ops.matmul` (output projection) | 1 | same |
| `infini.ops.matmul` (gate/up/down proj) | 3 | same |
| `infini.ops.swiglu` | 1 | 3 create+destroy + GetWS |
| `infini.ops.rotary_embedding` | 1 | 7+ create+destroy + 2 IndexSelect + GetWS |
| `infini.ops.reshape_and_cache` | 1 | D2H sync (slot_mapping) |
| `infini.ops.flash_attention` | 1 | 6+ create+destroy + GetWS (190 μs) + D2H sync |
| **Total per layer** | **13 infini.ops calls** | **~40 aclTensor create+destroy** |

For 24 layers: 312 infini.ops calls, ~960 aclTensor create+destroy cycles per decode step.

At current ~85 μs avg destroy cost: 960 × 85 μs = **81.6 ms** in descriptor cleanup alone
— exceeding the total decode step budget (~61 ms).

---

## Optimization Plan (ranked by expected impact)

### P0: CANN Graph Capture (eliminates all per-step overhead)

**Expected gain:** 3–5x throughput improvement (matches CUDA Graph on NVIDIA).

The fundamental problem is that eager-mode kernel dispatch on Ascend has ~85 μs per-descriptor
overhead. With 960 descriptors per step, host overhead is irreducible without graph capture.

CANN supports graph capture via `torch_npu.npu.CUDAGraph` (API-compatible with
`torch.cuda.CUDAGraph`). vLLM's `CompilationManager` already supports CUDA Graph mode —
the `InfiniPlatform` needs to:
1. Return `support_cudagraph = True` (or equivalent) from the platform
2. Handle NPU-specific stream capture/replay
3. Warm up the graph with actual batch sizes during profiling

**Scope:** `vllm_infini/platform.py`, possibly vLLM core patches for NPU graph support.

**Risk:** `torch_npu` graph capture may have CANN-level bugs or unsupported ops. Needs
incremental testing: capture a single layer first, then expand.

---

### P1: Cache `aclTensor` descriptors in operator instances

**Expected gain:** reduce Free overhead by ~50–70% (6–9 seconds).

Currently every `operator()` call creates 3–7 `aclTensor` descriptors via `aclCreateTensor`,
then destroys them at the end. Since decode shapes are fixed (same batch size, same hidden
dim per step), the descriptors can be cached on the operator instance:

```cpp
// In operator constructor (shapes are known):
t_a_ = detail::buildAclTensorMaybeTransposed(a, trans_a);
t_b_ = detail::buildAclTensorMaybeTransposed(b, trans_b);
t_out_ = ascend::buildAclTensor(c);

// In operator():
// Skip descriptor creation, use cached descriptors
aclnnMatmulGetWorkspaceSize(t_a_, t_b_, t_out_, ...);
aclnnMatmul(...);
// No aclDestroyTensor per call — freed in destructor
```

**Scope:** All kernel files in `src/ascend/`:
- `matmul/kernel.h` — 3 descriptors
- `rms_norm/kernel.h` — 4 descriptors
- `add_rms_norm/kernel.h` — 6 descriptors
- `flash_attention/kernel.h` — 6+ descriptors
- `rotary_embedding/kernel.h` — 7+ descriptors

**Constraint:** aclTensor descriptors reference data pointers. The cached descriptors must
be updated when the underlying data pointer changes (different output buffer on different
steps). For in-place ops (rotary, norms) this is not an issue. For matmul, the output buffer
is cached per layer (`_infini_out_buf`), so the pointer is stable.

**Risk:** Low. aclTensor is a metadata descriptor — caching is safe as long as the data
pointer, shape, and strides remain valid. The operator cache in `operator.h` already ensures
one operator instance per unique shape/dtype combination.

---

### P2: Eliminate remaining D2H sync points

**Expected gain:** 148 ms saved from sync stalls; improved NPU pipeline utilization.

Two sync points remain in the decode hot path:

1. **`reshape_and_cache`**: copies `slot_mapping` D2H with `aclrtSynchronizeStream` to
   compute scatter addresses on the host. Fix: use `aclnnScatterElements` or a custom kernel
   to do the scatter entirely on-device.

2. **`flash_attention`**: `extractSeqLengths` copies `cu_seqlens_kv` D2H to build
   `aclIntArray` for the CANN API. Fix: build `aclIntArray` from host-side metadata
   (vLLM already has `seq_lens` on the CPU in `CommonAttentionMetadata`) — no D2H copy
   needed.

**Scope:**
- `src/ascend/reshape_and_cache/kernel.h` — device-side scatter
- `src/ascend/flash_attention/kernel.h` — use CPU seq_lens from metadata
- `vllm-infini/vllm_infini/attention/backend.py` — pass CPU seq_lens to flash_attention

---

### P3: Executor caching for Flash Attention GetWorkspaceSize

**Expected gain:** 584 ms saved (190 μs × 3,072 calls).

`aclnnFusedInferAttentionScoreV4GetWorkspaceSize` takes 190 μs per call, called once per
layer per step. Since the shapes are identical across decode steps (same batch size, same
hidden dim), the workspace size is constant. Cache the `(workspace_size, executor)` pair
and skip `GetWorkspaceSize` on cache hit.

**Scope:** `src/ascend/flash_attention/kernel.h`

---

### P4: Trace and eliminate `aclnnCat` calls

**Expected gain:** 278 ms saved (12,481 calls).

`aclnnCat` calls likely come from PyTorch operations (`torch.cat`, `torch.stack`) in
vLLM's model code or attention path. Need to trace the source and restructure to avoid
concatenation, or replace with an `infini.ops` fused alternative.

**Scope:** grep for `torch.cat`/`torch.stack` in vLLM model code called during decode.

---

### P5: Fresh msprof capture

All analysis above is from a stale trace. Need to recapture with current code to validate
which bottlenecks remain and get accurate P0–P4 impact estimates.

```bash
docker exec vllm-infini bash -c "
  cd /workspace/vllm-infini &&
  VLLM_PLUGINS=infini msprof --output=/workspace/profile_output_v2 \
    python3 tests/bench_profile.py \
    --model /workspace/models/Qwen/Qwen2.5-0.5B-Instruct
"
```

---

## Implementation Priority

| Priority | Item | Expected impact | Complexity |
|---|---|---|---|
| **P0** | CANN Graph Capture | **3–5x throughput** | High — platform-level change |
| **P1** | Cache aclTensor descriptors | **2x throughput** (halves host time) | Medium — mechanical change |
| **P2** | Eliminate D2H sync points | Moderate — removes pipeline stalls | Medium |
| **P3** | FA executor caching | Moderate — 584 ms saved | Low |
| **P4** | Eliminate aclnnCat | Moderate — 278 ms saved | Low — investigation first |
| **P5** | Fresh msprof | Validation only | Low |

**Recommended order:** P5 (fresh msprof) → P1 (descriptor caching) → P3 (FA caching) → P2 (D2H) → P0 (graph capture).

P1 and P3 are low-risk, high-return changes that can be done immediately. P0 (graph capture)
is the ultimate solution but requires more investigation into `torch_npu` graph support.
