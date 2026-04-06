from __future__ import annotations

import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu_model_runner import GPUModelRunner


class InfiniModelRunner(GPUModelRunner):
    """Model runner that uses InfiniOps kernels for NPU inference."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        # Custom op overrides are registered by InfiniWorker before this is
        # called, so vLLM will instantiate the InfiniOps replacements when it
        # constructs the model layers.
        super().__init__(vllm_config, device)
