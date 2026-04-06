"""Functional test: vLLM LLM.generate() through InfiniPlatform.

Uses dummy weights (random tensors matching the model architecture) so no
model download is required.  The OPT-125m config bundled with vllm-ascend
tests provides the architecture definition.
"""
import pytest
import torch


FAKE_WEIGHT_PATH = "/vllm-workspace/vllm-ascend/tests/ut/fake_weight"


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
