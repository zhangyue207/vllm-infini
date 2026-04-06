def register():
    """Register the InfiniOps NPU platform plugin."""
    try:
        import torch

        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            return None
    except Exception:
        return None

    return "vllm_infini.platform.InfiniPlatform"
