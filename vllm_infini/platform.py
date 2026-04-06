from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.platforms import Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class InfiniPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "npu"
    device_type: str = "npu"
    dispatch_key: str = "PrivateUse1"
    dist_backend: str = "hccl"
    simple_compile_backend: str = "eager"
    ray_device_key: str = "NPU"
    device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.npu.get_device_name(device_id)

    @classmethod
    def get_device_capability(cls, device_id: int = 0):
        return None

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return f"npu:{device_id}"

    @classmethod
    def inference_mode(cls):
        return torch.inference_mode()

    @classmethod
    def is_async_output_supported(cls, enforce_eager: bool | None) -> bool:
        return False

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        torch.npu.set_device(device)

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        parallel_config = vllm_config.parallel_config
        parallel_config.worker_cls = "vllm_infini.worker.InfiniWorker"

        # Disable all compilation and custom op fusions for MVP — NPU does not
        # support the Triton-based custom fused kernels (norm_quant, act_quant).
        cc = vllm_config.compilation_config
        cc.level = 0
        cc.cudagraph_capture_sizes = []
        cc.custom_ops = ["none"]
        cc.pass_config.fuse_norm_quant = False
        cc.pass_config.fuse_act_quant = False

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        import torch_npu
        props = torch_npu._C._npu_getDeviceProperties(device_id)
        return int(props.cube_core_num)

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        import torch_npu
        props = torch_npu._C._npu_getDeviceProperties(device_id)
        return int(props.total_memory)

    @classmethod
    def get_current_memory_usage(cls, device=None) -> float:
        return float(torch.npu.max_memory_allocated(device))

    @classmethod
    def mem_get_info(cls, device=None) -> tuple[int, int]:
        return torch.npu.mem_get_info(device)

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend,
        attn_selector_config,
        num_heads: int | None = None,
    ) -> str:
        return "vllm_infini.attention.backend.InfiniAttentionBackend"
