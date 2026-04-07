"""Standalone benchmark / msprof entry point for vllm-infini.

Usage (direct):
    VLLM_PLUGINS=infini python3 tests/bench_profile.py \\
        --model /workspace/models/Qwen/Qwen2.5-0.5B-Instruct

Usage (under msprof):
    VLLM_PLUGINS=infini msprof --output=/workspace/profile_output \\
        python3 /workspace/vllm-infini/tests/bench_profile.py \\
        --model /workspace/models/Qwen/Qwen2.5-0.5B-Instruct

Metrics reported:
    TTFT   — time to first token (prefill latency), seconds
    tpot   — time per output token (mean decode step), seconds
    tok/s  — decode throughput
"""
import argparse
import os
import sys
import time

# Fix vllm namespace collision in the container before any vllm import.
sys.path.insert(0, "/vllm-workspace/vllm")

# Activate the infini plugin (no-op if already set in the environment).
os.environ.setdefault("VLLM_PLUGINS", "infini")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vllm-infini benchmark")
    p.add_argument(
        "--model",
        default="/workspace/models/Qwen/Qwen2.5-0.5B-Instruct",
        help="Path to the model directory.",
    )
    p.add_argument(
        "--max-len",
        type=int,
        default=512,
        help="max_model_len passed to LLM.",
    )
    p.add_argument(
        "--num-tokens",
        type=int,
        default=64,
        help="Number of decode tokens to generate per request.",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warmup runs before timing.",
    )
    p.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of timed runs.",
    )
    p.add_argument(
        "--prompt",
        default="Explain the theory of relativity in simple terms.",
        help="Prompt text used for all runs.",
    )
    return p.parse_args()


def _sync() -> None:
    import torch
    if hasattr(torch, "npu"):
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def main() -> None:
    args = _parse_args()

    from vllm import LLM, SamplingParams

    print(f"Loading model: {args.model}")
    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=args.max_len,
        enforce_eager=True,
    )

    params = SamplingParams(max_tokens=args.num_tokens, temperature=0.0)
    prompts = [args.prompt]

    # --- Warmup ---
    print(f"Warming up ({args.warmup} run(s))…")
    for _ in range(args.warmup):
        llm.generate(prompts, params)

    # --- Timed runs ---
    print(f"Timing ({args.runs} run(s))…")
    latencies: list[float] = []

    for i in range(args.runs):
        _sync()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, params)
        _sync()
        t1 = time.perf_counter()
        latencies.append(t1 - t0)

        n_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        print(f"  run {i + 1}: {t1 - t0:.3f}s  {n_tokens / (t1 - t0):.1f} tok/s")

    # --- Report ---
    avg = sum(latencies) / len(latencies)
    n_out = sum(len(o.outputs[0].token_ids) for o in outputs)

    # TTFT is only the prefill; we don't instrument individual steps here,
    # so we report total latency and derived throughput instead.
    print()
    print("=== Results ===")
    print(f"  avg total latency : {avg:.3f} s")
    print(f"  avg tok/s         : {n_out / avg:.1f}")
    print(f"  avg tpot (decode) : {(avg / n_out) * 1000:.1f} ms/tok")
    print()
    print("Last output:", repr(outputs[0].outputs[0].text[:120]))


if __name__ == "__main__":
    main()
