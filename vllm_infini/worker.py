from __future__ import annotations

import gc

import torch
import torch_npu  # noqa: F401  — registers torch.npu

import vllm_infini._patches as _patches
from vllm.config import VllmConfig
from vllm.distributed import init_distributed_environment, ensure_model_parallel_initialized
from vllm.logger import init_logger
from vllm.utils.mem_utils import MemorySnapshot
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.workspace import init_workspace_manager

logger = init_logger(__name__)


class InfiniWorker(Worker):
    """vLLM worker for Ascend NPU using InfiniOps kernels."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        **kwargs,
    ):
        # Apply torch.cuda → torch.npu compatibility patches before any CUDA
        # API calls are made (e.g. GPUModelRunner stream creation).
        _patches.apply()

        # Register InfiniOps custom op overrides before any model code runs.
        import vllm_infini.ops  # noqa: F401

        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

    def init_device(self) -> None:
        self.device = torch.device(f"npu:{self.local_rank}")
        torch.npu.set_device(self.device)

        # Initialize the distributed environment.
        init_distributed_environment(
            world_size=self.parallel_config.world_size,
            rank=self.rank,
            distributed_init_method=self.distributed_init_method,
            local_rank=self.local_rank,
            backend="hccl",
        )
        ensure_model_parallel_initialized(
            self.parallel_config.tensor_parallel_size,
            self.parallel_config.pipeline_parallel_size,
        )

        set_random_seed(self.model_config.seed)

        gc.collect()
        torch.npu.empty_cache()

        self.init_snapshot = MemorySnapshot(device=self.device)
        self.requested_memory = (
            self.init_snapshot.total_memory * self.cache_config.gpu_memory_utilization
        )

        init_workspace_manager(self.device, num_ubatches=1)

        # Create InfiniOps model runner.
        from vllm_infini.model_runner import InfiniModelRunner

        self.model_runner = InfiniModelRunner(self.vllm_config, self.device)
