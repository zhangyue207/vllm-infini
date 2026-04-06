"""Functional tests: vLLM LLM.generate() through InfiniPlatform.

Two test levels:
- test_llm_generate_dummy: uses dummy weights (random tensors), no model needed.
- test_llm_generate_real: uses real Qwen2.5-0.5B-Instruct weights.
"""
import pytest
import torch


FAKE_WEIGHT_PATH = "/vllm-workspace/vllm-ascend/tests/ut/fake_weight"
REAL_MODEL_PATH = "/workspace/models/Qwen/Qwen2.5-0.5B-Instruct"
LLAMA_8B_PATH = "/workspace/models/9g_8b_thinking_llama"


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
def test_platform_is_infini():
    """InfiniPlatform must be selected when VLLM_PLUGINS=infini."""
    from vllm.platforms import current_platform

    assert type(current_platform).__name__ == "InfiniPlatform", (
        f"Expected InfiniPlatform, got {type(current_platform).__name__}"
    )


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
def test_llm_generate_dummy():
    """Run LLM.generate() end-to-end with dummy weights on NPU.

    The output tokens will be arbitrary (random weights), but the call must
    complete without error and return the requested number of tokens.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=FAKE_WEIGHT_PATH,
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=64,
        num_gpu_blocks_override=4,
        enforce_eager=True,
    )

    outputs = llm.generate(
        [{"prompt_token_ids": [1, 2, 3, 4, 5]}],
        SamplingParams(max_tokens=8, temperature=0.0),
    )

    assert len(outputs) == 1
    assert len(outputs[0].outputs) == 1
    assert len(outputs[0].outputs[0].token_ids) == 8


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
def test_llm_generate_real():
    """Run LLM.generate() with real Qwen2.5-0.5B-Instruct weights on NPU.

    Verifies that the model loads, runs a prefill + decode pass, and returns
    coherent (non-empty) text output.
    """
    import os

    if not os.path.isdir(REAL_MODEL_PATH):
        pytest.skip(f"Real model not found at {REAL_MODEL_PATH}")

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=REAL_MODEL_PATH,
        dtype="float16",
        max_model_len=512,
        enforce_eager=True,
    )

    outputs = llm.generate(
        ["Hello, who are you?"],
        SamplingParams(max_tokens=32, temperature=0.0),
    )

    assert len(outputs) == 1
    text = outputs[0].outputs[0].text
    assert len(text) > 0, "Expected non-empty output"
    print(f"\nReal model output: {text!r}")


@pytest.mark.skipif(not _npu_available(), reason="NPU not available")
def test_llm_generate_llama_8b():
    """Run LLM.generate() with 9g_8b_thinking_llama (Llama-8B, GQA) on NPU.

    Exercises the GQA path (32 query heads, 2 KV heads) with real weights.
    """
    import os

    if not os.path.isdir(LLAMA_8B_PATH):
        pytest.skip(f"Model not found at {LLAMA_8B_PATH}")

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=LLAMA_8B_PATH,
        dtype="float16",
        max_model_len=1024,
        enforce_eager=True,
    )

    outputs = llm.generate(
        ["What is 1+1?"],
        SamplingParams(max_tokens=64, temperature=0.0),
    )

    assert len(outputs) == 1
    text = outputs[0].outputs[0].text
    assert len(text) > 0, "Expected non-empty output"
    print(f"\nLlama-8B output: {text!r}")
